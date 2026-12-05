"""Temporal signal for fact-check retrieval (S2-5).

A fact-check is usually published close to the social-media post it answers, and both carry
timestamps (`instances`, Unix seconds or offset-aware ISO datetimes). The re-scoring uses:

- timestamps: `earliest_timestamp` (min over the valid instance timestamps), `delta_days`
  (post time minus fact-check time in days; positive = the fact-check came first).
- features f(dt): `LLRPrior` (log-likelihood ratio of a gold vs a hard-negative histogram over a
  signed log scale, fitted on the train split only) and `Decay` (log-form exponential decay).
  A missing timestamp gives a neutral value (LLR 0, decay -1), never an exception.
- re-scoring: s(d) = base(d)/base(top1) + lam * f(dt(post, d)) over each post's existing
  candidate list. The base is either a recomputed weighted RRF score (fusion runs) or 1/(k+rank)
  for a single run; with lam = 0 the original ranking is reproduced exactly (ties are broken by
  the original position). Works on any {post_id: [fc_id, ...]} predictions.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from src.retrieval.fusion import rrf_fuse

DAY = 86400.0
# Timestamps outside this window are treated as unparseable (the data has fact-checks "from" 2108).
TS_MIN = 631152000.0  # 1990-01-01
TS_MAX = 1672531200.0  # 2023-01-01
SCORE_K = 60  # RRF constant used for the rank-based base score of a single run

# ---------------------------------------------------------------------------
# timestamps and delta t
# ---------------------------------------------------------------------------


def instance_timestamps(instances, lo=TS_MIN, hi=TS_MAX):
    """Valid timestamps (float seconds) of a parsed `instances` cell; [] if none.

    Each instance is a (timestamp, platform_or_url) pair; the timestamp may be None, and the
    cell may be '' (unparsed) or empty. ISO strings must include a UTC offset.
    Invalid dates and values outside [lo, hi] are dropped.
    """
    out = []
    if not isinstance(instances, (list, tuple)):
        return out
    for inst in instances:
        if not isinstance(inst, (list, tuple)) or not inst:
            continue
        t = inst[0]
        if isinstance(t, str):
            try:
                date = datetime.fromisoformat(t)
                if date.tzinfo is None:
                    continue
                t = date.timestamp()
            except (ValueError, OverflowError, OSError):
                continue
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
            continue
        if lo <= t <= hi:
            out.append(float(t))
    return out


def earliest_timestamp(instances, how="min", lo=TS_MIN, hi=TS_MAX):
    """Earliest (how='min') or latest (how='max') valid instance timestamp, or None."""
    if how not in ("min", "max"):
        raise ValueError("how must be 'min' or 'max'")
    ts = instance_timestamps(instances, lo, hi)
    if not ts:
        return None
    return min(ts) if how == "min" else max(ts)


def delta_days(post_ts, fc_ts):
    """Post time minus fact-check time in days (positive = fact-check published first); None if either is missing."""
    if post_ts is None or fc_ts is None:
        return None
    return (post_ts - fc_ts) / DAY


def times_from_frame(df, how="min"):
    """{id: earliest timestamp or None} for a posts or fact-checks DataFrame with an `instances` column."""
    return {int(i): earliest_timestamp(v, how) for i, v in zip(df.index, df["instances"])}


def dt_array(post_ts, fc_ts_list):
    """Delta t (days) of one post against many fact-check times; NaN where a time is missing."""
    if post_ts is None:
        return np.full(len(fc_ts_list), np.nan)
    f = np.array([np.nan if t is None else t for t in fc_ts_list], dtype=np.float64)
    return (post_ts - f) / DAY


def signed_log(dt):
    """sign(dt) * ln(1 + |dt|), elementwise; NaN stays NaN."""
    dt = np.asarray(dt, dtype=np.float64)
    return np.sign(dt) * np.log1p(np.abs(dt))


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------

DEFAULT_EDGES = np.linspace(-10.0, 10.0, 41)  # 40 bins of width 0.5 on the signed log scale
DEFAULT_ALPHA = 1.0
DEFAULT_CLIP = 4.0


def histogram(x, edges):
    """Counts of the finite values of x per bin; values outside the edges go to the end bins."""
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    idx = np.clip(np.digitize(x, edges) - 1, 0, len(edges) - 2)
    return np.bincount(idx, minlength=len(edges) - 1).astype(np.float64)


class LLRPrior:
    """Histogram log-likelihood ratio log p_gold(dt) - log p_neg(dt) on the signed log scale.

    `llr[i]` is the value of bin i (edges[i] <= x < edges[i+1]). Out-of-range x falls into the end
    bins; a missing dt (NaN/None) gives 0. Values are clipped to [-clip, clip].
    """

    name = "llr"

    def __init__(self, edges, llr, meta=None):
        self.edges = np.asarray(edges, dtype=np.float64)
        self.llr = np.asarray(llr, dtype=np.float64)
        if len(self.llr) != len(self.edges) - 1:
            raise ValueError("llr must have one value per bin")
        self.meta = meta or {}

    @classmethod
    def fit(cls, gold_dt, neg_dt, edges=DEFAULT_EDGES, alpha=DEFAULT_ALPHA, clip=DEFAULT_CLIP, meta=None):
        """Fit from delta-t samples in days (NaN/None entries are ignored). Laplace smoothing `alpha` per bin."""
        edges = np.asarray(edges, dtype=np.float64)
        cg = histogram(signed_log(_as_float(gold_dt)), edges)
        cn = histogram(signed_log(_as_float(neg_dt)), edges)
        nb = len(edges) - 1
        pg = (cg + alpha) / (cg.sum() + alpha * nb)
        pn = (cn + alpha) / (cn.sum() + alpha * nb)
        llr = np.clip(np.log(pg) - np.log(pn), -clip, clip)
        m = {"alpha": alpha, "clip": clip, "n_gold": int(cg.sum()), "n_neg": int(cn.sum()),
             "gold_counts": cg.astype(int).tolist(), "neg_counts": cn.astype(int).tolist()}
        m.update(meta or {})
        return cls(edges, llr, m)

    def __call__(self, dt):
        dt = _as_float(dt)
        x = signed_log(dt)
        idx = np.clip(np.digitize(np.where(np.isfinite(x), x, 0.0), self.edges) - 1, 0, len(self.llr) - 1)
        return np.where(np.isfinite(x), self.llr[idx], 0.0)

    def to_dict(self):
        return {"edges": self.edges.tolist(), "llr": [round(float(v), 6) for v in self.llr], **self.meta}

    @classmethod
    def from_dict(cls, d):
        meta = {k: v for k, v in d.items() if k not in ("edges", "llr")}
        return cls(d["edges"], d["llr"], meta)


class Decay:
    """Log-form exponential decay -|dt|/tau (clipped at -max_units); missing dt -> -1 (the value at |dt| = tau)."""

    name = "decay"

    def __init__(self, tau, max_units=10.0):
        if tau <= 0:
            raise ValueError("tau must be positive")
        self.tau, self.max_units = float(tau), float(max_units)

    def __call__(self, dt):
        dt = _as_float(dt)
        v = -np.minimum(np.abs(dt) / self.tau, self.max_units)
        return np.where(np.isfinite(dt), v, -1.0)


def _as_float(a):
    return np.array([np.nan if v is None else v for v in a], dtype=np.float64) if isinstance(a, (list, tuple)) else np.asarray(a, dtype=np.float64)


# ---------------------------------------------------------------------------
# base scores and re-scoring
# ---------------------------------------------------------------------------


def rrf_scores(runs, weights, k):
    """Weighted RRF scores {post: {fc: score}} with exactly the arithmetic of fusion.rrf_fuse (same loop and order)."""
    out = {}
    posts = sorted({str(p) for p in runs[0]}, key=int)
    norm = [{str(p): [int(f) for f in fcs] for p, fcs in run.items()} for run in runs]
    for p in posts:
        score = {}
        for w, run in zip(weights, norm):
            seen = set()
            for rank, fc in enumerate(run[p], start=1):
                if fc in seen:
                    continue
                seen.add(fc)
                score[fc] = score.get(fc, 0.0) + w / (k + rank)
        out[p] = score
    return out


def rank_scores(run, k=SCORE_K):
    """Base scores 1/(k + rank) for a single ranked run."""
    return {str(p): {int(fc): 1.0 / (k + r) for r, fc in enumerate(fcs, start=1)} for p, fcs in run.items()}


def check_baseline_consistency(preds, scores, name="base run"):
    """Raise ValueError unless `scores` (the saved fused scores) agree with the saved ranking `preds`.

    For every post the saved list must be non-increasing in the saved score, contain only scored
    candidates, and be a top-prefix: no unlisted candidate may score above the last saved one.
    Ties are not checked against fusion's best-rank / id rule; this is harmless because the scores
    come from the same fusion run (`results/<run>/scores.json`) and `rescore` keeps the base order
    on ties. A scores file that does not belong to the saved ranking breaks at least one of these.
    """
    if {str(p) for p in preds} != set(scores):
        raise ValueError(f"{name}: saved ranking and saved scores cover different posts")
    for p, fcs in preds.items():
        sc = scores[str(p)]
        fcs = [int(f) for f in fcs]
        missing = [f for f in fcs if f not in sc]
        if missing:
            raise ValueError(f"{name}: post {p} has saved candidates absent from the recomputed inputs; "
                             "the fusion inputs changed since the run was saved")
        vals = [sc[f] for f in fcs]
        if any(a < b for a, b in zip(vals, vals[1:])):
            raise ValueError(f"{name}: post {p} saved order is not the recomputed RRF order; "
                             "the fusion inputs changed since the run was saved")
        rest = set(sc) - set(fcs)
        if fcs and rest and max(sc[f] for f in rest) > vals[-1]:
            raise ValueError(f"{name}: post {p} has a higher-scoring candidate outside the saved list; "
                             "the fusion inputs changed since the run was saved")


def check_baseline_exact(preds, runs, weights, k, name="base run"):
    """Raise ValueError unless re-running `rrf_fuse` on the current input runs gives exactly the saved ranking.

    Compares, for every post, the saved list with the fused list over the saved depth (exact list
    equality, so ties and the cut-off are covered too). The error names `name` and the first
    mismatching post id (posts in numeric order).
    """
    saved = {str(p): [int(f) for f in fcs] for p, fcs in preds.items()}
    depth = max((len(v) for v in saved.values()), default=0)
    fused = rrf_fuse(runs, weights, k=k, top_n=depth)
    if set(fused) != set(saved):
        raise ValueError(f"{name}: saved ranking and recomputed fusion cover different posts")
    for p in sorted(saved, key=int):
        if fused[p][:len(saved[p])] != saved[p]:
            raise ValueError(f"{name}: first mismatch at post {p}: the saved fused ranking is not reproduced by the "
                             "current fusion inputs (inputs changed since the run was saved)")


def rescore(preds, post_time, fc_time, feature, lam, base_scores=None, top_n=100):
    """Re-rank every post's candidate list: s(d) = base(d)/base(top1) + lam * feature(dt).

    preds: {post_id: [fc_id, ...]} base ranking (best first; the candidate set). base_scores:
    {post_id: {fc_id: score}} (default 1/(60+rank)). post_time/fc_time: {id: unix seconds or None}.
    feature: callable on an array of dt in days (LLRPrior, Decay). Ties keep the base order, so
    lam = 0 reproduces `preds` (truncated to top_n) exactly. Returns {str(post_id): [int fc_id, ...]}.
    """
    if lam < 0:
        raise ValueError("lam must be >= 0")
    out = {}
    for p, fcs in preds.items():
        fcs = [int(f) for f in fcs][:top_n]  # candidate depth is fixed before any temporal score is applied
        if not fcs:
            out[str(p)] = []
            continue
        if base_scores is None:
            base = np.array([1.0 / (SCORE_K + r) for r in range(1, len(fcs) + 1)])
        else:
            bs = base_scores[str(p)]
            base = np.array([bs[f] for f in fcs], dtype=np.float64)
        top = base.max()
        base = base / top if top > 0 else base
        if lam == 0:  # no temporal term: keep the base order untouched
            out[str(p)] = fcs[:top_n]
            continue
        dts = dt_array(post_time.get(int(p)), [fc_time.get(f) for f in fcs])
        s = base + lam * feature(dts)
        order = sorted(range(len(fcs)), key=lambda i: (-s[i], i))
        out[str(p)] = [fcs[i] for i in order][:top_n]
    return out
