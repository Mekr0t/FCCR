r"""Deployment-style evaluation of the temporal signal on dev (S2-12).

Usage:
    .venv\Scripts\python.exe scripts\temporal_deployment.py

For each track and system (RRF B base, RRF B + temporal LLR, dense base, dense + temporal LLR) the
saved top-100 prediction lists of results/<run>/ are scored twice:

- unfiltered: as saved (asserted equal to the run's metrics.json headline S@10 / MRR@10);
- deployment filter: every candidate whose fact-check timestamp is strictly after the post
  timestamp (dt < 0) is removed; the order of the survivors is kept. A candidate or post with no
  valid timestamp is KEPT (we cannot tell). Gold is unchanged.

Before scoring, the run's prediction post ids must equal the dev reference ids (else ValueError).
Approximation: the filter is applied to the existing top-100 lists, not to a retrieval over a
filtered pool; nothing beyond rank 100 is backfilled (posts left with < 10 candidates are counted).
The LLR prior is not refitted. Only the dev split is supported (no test flag exists).
Outputs: results/temporal/deployment_eval.json (the .md table and paragraph are written by hand
from it).
"""

import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from run_bm25 import resolve  # noqa: E402
from run_fusion import _scores  # noqa: E402
from run_temporal import _read_json, load_times  # noqa: E402
from src.data import eval_units, load_reference  # noqa: E402
from src.temporal import dt_array  # noqa: E402

SPLIT = "dev"
DATA_DIR = "data/raw/semeval2025_task7_data/train_dev_sets"
K = 10
SYSTEMS = {
    "monolingual": [("RRF B (base)", "rrf_mono_dev_B_k10_wb0.3"), ("RRF B + temporal LLR", "temporal_mono_dev_rrfB_llr_l0.1"),
                    ("dense (base)", "dense_mono_dev_both"), ("dense + temporal LLR", "temporal_mono_dev_dense_llr_l0.1")],
    "crosslingual": [("RRF B (base)", "rrf_cross_dev_B_k30_wb0.5"), ("RRF B + temporal LLR", "temporal_cross_dev_rrfB_llr_l0.3"),
                     ("dense (base)", "dense_cross_dev_eng"), ("dense + temporal LLR", "temporal_cross_dev_dense_llr_l0.3")],
}
FILTER_DEF = ("drop every candidate with fact-check time strictly after the post time (dt = post - fact-check < 0 days); "
              "candidates with a missing timestamp on either side are kept; order of survivors kept; gold unchanged")
APPROX_NOTE = ("The filter is applied to the existing top-100 lists, not to a re-run of retrieval over a filtered pool; "
               "candidates beyond rank 100 are not backfilled. For the single dense run (dense base rows) the filtered numbers are "
               "therefore a lower bound on a true filtered retrieval. For the RRF and temporal rows the scores depend on the "
               "unfiltered input ranks, so filtering before fusion/re-scoring could reorder the survivors in either direction: "
               "those rows are approximations whose direction is not guaranteed. "
               "The LLR prior was fitted on unfiltered train data and is not refitted.")


def filter_after_post(preds, post_time, fc_time):
    """Drop candidates dated strictly after the post (dt < 0); keep missing-time ones and the order.

    Returns (filtered {str(post): [fc, ...]}, {str(post): n candidates kept only because a timestamp is missing}).
    """
    out, n_unknown = {}, {}
    for p, fcs in preds.items():
        fcs = [int(f) for f in fcs]
        dts = dt_array(post_time.get(int(p)), [fc_time.get(f) for f in fcs])
        out[str(p)] = [f for f, d in zip(fcs, dts) if not d < 0]  # NaN (unknown) compares False -> kept
        n_unknown[str(p)] = int(sum(1 for d in dts if d != d))
    return out, n_unknown


def gold_survivors(gold, post_time, fc_time):
    """{post: set of gold fc ids the filter would keep (dt >= 0 or unknown)}; a post is answerable iff non-empty."""
    out = {}
    for p, g in gold.items():
        g = sorted(int(x) for x in g)
        dts = dt_array(post_time.get(int(p)), [fc_time.get(f) for f in g])
        out[str(p)] = {f for f, d in zip(g, dts) if not d < 0}
    return out


def s_at_k(preds, gold, posts, k=K):
    """Micro S@k over the given posts (None if there are none)."""
    posts = list(posts)
    if not posts:
        return None
    return sum(1 for p in posts if set(preds[p][:k]) & {int(x) for x in gold[p]}) / len(posts)


def require_same_posts(preds, gold, run):
    """Raise ValueError unless the prediction post ids equal the reference post ids (both str keys).

    Without this, a missing post that was already a miss leaves headline S@10/MRR unchanged, while
    subset metrics built from the prediction ids silently change.
    """
    preds_ids, gold_ids = {str(p) for p in preds}, {str(p) for p in gold}
    if preds_ids == gold_ids:
        return
    missing, extra = sorted(gold_ids - preds_ids), sorted(preds_ids - gold_ids)
    raise ValueError(
        f"{run}: prediction post ids differ from the dev reference: {len(missing)} missing "
        f"(first: {missing[:5]}), {len(extra)} extra (first: {extra[:5]}); regenerate the run's predictions")


def evaluate_system(name, run, track, ctx):
    gold, post_langs, post_time, fc_time = ctx["gold"], ctx["post_langs"], ctx["post_time"], ctx["fc_time"]
    preds = {str(p): [int(f) for f in v] for p, v in _read_json(os.path.join("results", run, "predictions.json")).items()}
    require_same_posts(preds, gold, run)
    rec = _read_json(os.path.join("results", run, "metrics.json"))
    s0, m0, _ = _scores(preds, gold, post_langs, track, K)
    assert abs(s0 - rec["headline_s_at_10"]) < 1e-12 and abs(m0 - rec["headline_mrr_at_10"]) < 1e-12, \
        f"{run}: recomputed ({s0}, {m0}) differs from metrics.json ({rec['headline_s_at_10']}, {rec['headline_mrr_at_10']})"
    filt, n_unknown = filter_after_post(preds, post_time, fc_time)
    s1, m1, _ = _scores(filt, gold, post_langs, track, K)
    surv = gold_survivors(gold, post_time, fc_time)
    ans = [p for p in preds if surv[p]]
    n = len(preds)
    total = sum(len(v) for v in preds.values())
    removed = total - sum(len(v) for v in filt.values())
    return {
        "system": name, "run": run, "n_posts": n,
        "unfiltered": {"s_at_10": s0, "mrr_at_10": m0},
        "filtered": {"s_at_10": s1, "mrr_at_10": m1},
        "answerable_posts": len(ans), "answerable_share": len(ans) / n,
        "filtered_s_at_10_on_answerable_micro": s_at_k(filt, gold, ans),
        "unfiltered_s_at_10_on_answerable_micro": s_at_k(preds, gold, ans),
        "unfiltered_s_at_10_micro_all": s_at_k(preds, gold, preds),
        "filtered_s_at_10_micro_all": s_at_k(filt, gold, preds),
        "posts_with_lt10_candidates_after_filter": sum(1 for p in filt if len(filt[p]) < K),
        "posts_with_lt10_candidates_before_filter": sum(1 for p in preds if len(preds[p]) < K),
        "candidates_removed": removed, "candidates_removed_share": removed / total,
        "candidates_kept_for_missing_timestamp": sum(n_unknown.values()),
        "candidates_kept_for_missing_timestamp_share": sum(n_unknown.values()) / total,
    }


def gold_after_share(gold, post_time, fc_time):
    """Share of gold pairs with both dates whose fact-check is dated after the post."""
    a = b = 0
    for p, g in gold.items():
        g = sorted(g)
        for d in dt_array(post_time.get(int(p)), [fc_time.get(f) for f in g]):
            if d == d:
                b += 1
                a += bool(d < 0)
    return {"pairs_with_both_dates": b, "gold_after_post": a, "share": a / b if b else None}


def build():
    post_time, fc_time = load_times(DATA_DIR)
    split_dir = resolve(DATA_DIR)
    result = {"split": SPLIT, "filter": FILTER_DEF, "approximation": APPROX_NOTE, "tracks": {}, "gold_after_post": {}}
    for track, systems in SYSTEMS.items():
        units = eval_units(split_dir, track, SPLIT)
        gold = {str(p): {int(x) for x in v} for p, v in load_reference(split_dir, track).items()}
        post_langs = {p: u["lang"] for u in units for p in u["post_ids"]}
        ctx = {"gold": gold, "post_langs": post_langs, "post_time": post_time, "fc_time": fc_time}
        result["tracks"][track] = [evaluate_system(n, r, track, ctx) for n, r in systems]
        result["gold_after_post"][track] = gold_after_share(gold, post_time, fc_time)
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv:
        if any("test" in a for a in argv):
            raise SystemExit("refusing: this script evaluates the dev split only (no test option exists)")
        raise SystemExit("this script takes no arguments")
    res = build()
    with open(resolve("results/temporal/deployment_eval.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    for t in SYSTEMS:
        for r in res["tracks"][t]:
            print(t, r["system"], f"{r['unfiltered']['s_at_10']:.4f}/{r['unfiltered']['mrr_at_10']:.4f}",
                  f"{r['filtered']['s_at_10']:.4f}/{r['filtered']['mrr_at_10']:.4f}",
                  f"ans {r['answerable_posts']}/{r['n_posts']}={r['answerable_share']:.4f}",
                  f"ans-S@10 {r['filtered_s_at_10_on_answerable_micro']:.4f}",
                  f"<10: {r['posts_with_lt10_candidates_after_filter']}",
                  f"removed {r['candidates_removed_share']:.3f} unknown {r['candidates_kept_for_missing_timestamp_share']:.3f}")
        print(t, "gold after post:", res["gold_after_post"][t])


if __name__ == "__main__":
    main()
