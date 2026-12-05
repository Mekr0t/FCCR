"""Cross-encoder reranking of fused candidate lists (S2-3, issue #9).

- `CrossEncoderScorer`: lazy wrapper around a sentence-transformers CrossEncoder
  (default BAAI/bge-reranker-v2-m3, 568M parameters), fp16 on GPU, small batches, pairs sorted by
  length (longest first) so padding is minimal and an out-of-memory error shows up immediately.
  It returns raw logits (identity activation): the default sigmoid of a single-label CrossEncoder,
  computed in fp16, rounds every logit above ~8 to exactly 1.0 and ties the strongest candidates.
  The ranking of logits equals the ranking of sigmoids, and `interp` min-max normalises anyway.
- `ScoreStore`: on-disk, append-only cache of (post_id, fc_id) -> score, one JSON line per pair,
  with a hash of the exact (post text, fact-check text) pair so a changed text is re-scored. One
  store per (model, max_length, split dir, text variant). Reranking the top 20/50/100 of the same
  candidate lists therefore scores every pair once.
- `rerank_post` / `rerank_all`: pure functions (no model) that reorder the top-N of each
  candidate list and keep ranks N+1.. unchanged, so the output stays as deep as the input and
  candidate recall at the input depth is unchanged. Methods:
    * ``ce``     - cross-encoder score alone (ties: better fused rank first);
    * ``rrf``    - weighted RRF of the cross-encoder ranking and the fused ranking inside the head:
                   w_ce / (rrf_k + rank_ce) + w_fusion / (rrf_k + rank_fusion);
    * ``interp`` - weighted sum alpha * minmax(ce) + (1 - alpha) * linear fused-rank score
                   1 - (rank_fusion - 1) / (N - 1); both parts lie in [0, 1] inside the head.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from src.retrieval.dense import _hash, model_slug

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
METHODS = ("ce", "rrf", "interp")
ACTIVATION = "identity"  # scores are raw logits; part of the cache key


def pair_hash(post_text, fc_text):
    """Hash of the exact text pair fed to the cross-encoder."""
    return _hash(post_text + "\x1f" + fc_text)


def store_dir(root, model_name, max_length, split_name, variant):
    return os.path.join(root, "cache", "rerank", f"{model_slug(model_name)}_L{int(max_length)}_{ACTIVATION}",
                        split_name, variant)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class CrossEncoderScorer:
    """Lazy CrossEncoder in eval mode (fp16 on GPU). `score(pairs)` returns float32 scores."""

    def __init__(self, model_name=DEFAULT_MODEL, max_length=512, batch_size=16, device=None):
        self.model_name, self.max_length, self.batch_size = model_name, int(max_length), int(batch_size)
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            m = CrossEncoder(self.model_name, max_length=self.max_length, device=self.device)
            if self.device == "cuda":
                m = m.half()
            m.eval()
            self._model = m
        return self._model

    def score(self, pairs, sort=True):
        """Scores for [(post_text, fc_text), ...] in input order."""
        import torch

        if not pairs:
            return np.zeros(0, dtype=np.float32)
        order = np.argsort([-(len(a) + len(b)) for a, b in pairs], kind="stable") if sort else np.arange(len(pairs))
        with torch.inference_mode():
            s = self.model.predict([pairs[i] for i in order], batch_size=self.batch_size,
                                   activation_fn=torch.nn.Identity(), show_progress_bar=False,
                                   convert_to_numpy=True)
        out = np.empty(len(pairs), dtype=np.float32)
        out[order] = np.asarray(s, dtype=np.float32).reshape(-1)
        return out

    def sync(self):
        """Wait for queued GPU work (for wall-clock timing)."""
        import torch

        if self.device == "cuda":
            torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# Score cache
# ---------------------------------------------------------------------------

class ScoreStore:
    """Append-only JSONL cache {(post_id, fc_id): score} keyed also by the pair-text hash."""

    def __init__(self, dir, model, max_length):
        self.dir = dir
        self.path = os.path.join(dir, "scores.jsonl")
        self.meta = {"model": model, "max_length": int(max_length), "activation": ACTIVATION}
        self._d = {}
        meta_path = os.path.join(dir, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                if json.load(f) != self.meta:
                    raise ValueError(f"score store {dir} was built for another model/max_length/activation")
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:  # a line cut by a crash; the pair is re-scored
                        continue
                    self._d[(str(r["p"]), str(r["f"]))] = (int(r["h"]), float(r["s"]))

    def __len__(self):
        return len(self._d)

    def lookup(self, post_id, fc_id, h):
        v = self._d.get((str(post_id), str(fc_id)))
        return v[1] if v is not None and v[0] == h else None

    def add(self, rows):
        """rows: iterable of (post_id, fc_id, hash, score); appended and flushed immediately."""
        rows = list(rows)
        if not rows:
            return
        os.makedirs(self.dir, exist_ok=True)
        meta_path = os.path.join(self.dir, "meta.json")
        if not os.path.exists(meta_path):
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(self.meta, f)
        with open(self.path, "a", encoding="utf-8") as f:
            for p, fc, h, s in rows:
                f.write(json.dumps({"p": str(p), "f": str(fc), "h": int(h), "s": float(s)}) + "\n")
                self._d[(str(p), str(fc))] = (int(h), float(s))


def score_pairs(scorer, store, items, chunk=4096, log=print):
    """Scores for items [(post_id, fc_id, post_text, fc_text), ...], from the store where possible.

    Missing pairs are scored in chunks and saved after each chunk (a crash loses at most one chunk).
    Returns ({(str post_id, str fc_id): score}, info) with info = n, n_cached, n_scored, score_s.
    """
    out, todo = {}, []
    for p, fc, pt, ft in items:
        h = pair_hash(pt, ft)
        s = store.lookup(p, fc, h)
        if s is None:
            todo.append((p, fc, h, pt, ft))
        else:
            out[(str(p), str(fc))] = s
    info = {"n": len(items), "n_cached": len(items) - len(todo), "n_scored": len(todo), "score_s": 0.0}
    for s0 in range(0, len(todo), chunk):
        part = todo[s0 : s0 + chunk]
        t0 = time.time()
        sc = scorer.score([(pt, ft) for _, _, _, pt, ft in part])
        scorer.sync()
        info["score_s"] += time.time() - t0
        store.add((p, fc, h, s) for (p, fc, h, _, _), s in zip(part, sc))
        for (p, fc, _, _, _), s in zip(part, sc):
            out[(str(p), str(fc))] = float(s)
        done = min(s0 + chunk, len(todo))
        rate = done / info["score_s"] if info["score_s"] else 0.0
        log(f"  scored {done}/{len(todo)} new pairs ({rate:.0f} pairs/s)")
    return out, info


# ---------------------------------------------------------------------------
# Reranking (pure)
# ---------------------------------------------------------------------------

def _minmax(xs):
    lo, hi = min(xs), max(xs)
    if hi == lo:
        return [0.0] * len(xs)
    return [(x - lo) / (hi - lo) for x in xs]


def rerank_post(cands, ce, n, method="ce", rrf_k=60, w_ce=1.0, w_fusion=1.0, alpha=0.5):
    """Rerank the top-n of one fused candidate list.

    cands: fc ids ranked best first (fused order). ce: {fc_id: cross-encoder score} for at least
    cands[:n]. Returns a new list: reranked head followed by cands[n:] unchanged.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if n < 1:
        raise ValueError("n must be >= 1")
    head, tail = list(cands[:n]), list(cands[n:])
    if not head:
        return tail
    fr = {f: i + 1 for i, f in enumerate(head)}
    by_ce = sorted(head, key=lambda f: (-ce[f], fr[f]))
    if method == "ce":
        order = by_ce
    elif method == "rrf":
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        cr = {f: i + 1 for i, f in enumerate(by_ce)}
        sc = {f: w_ce / (rrf_k + cr[f]) + w_fusion / (rrf_k + fr[f]) for f in head}
        order = sorted(head, key=lambda f: (-sc[f], fr[f]))
    else:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        m = len(head)
        cen = dict(zip(head, _minmax([ce[f] for f in head])))
        lin = {f: (1.0 - (fr[f] - 1) / (m - 1)) if m > 1 else 1.0 for f in head}
        sc = {f: alpha * cen[f] + (1.0 - alpha) * lin[f] for f in head}
        order = sorted(head, key=lambda f: (-sc[f], fr[f]))
    return order + tail


def rerank_all(cand_preds, scores, n, **params):
    """Apply `rerank_post` to every post.

    cand_preds: {post_id: [fc_id, ...]}. scores: {(str post_id, str fc_id): score}.
    Returns {str(post_id): [int(fc_id), ...]}.
    """
    out = {}
    for p, fcs in cand_preds.items():
        fcs = [int(f) for f in fcs]
        ce = {f: scores[(str(p), str(f))] for f in fcs[:n]}
        out[str(p)] = rerank_post(fcs, ce, n, **params)
    return out
