r"""Train-split analysis of the temporal signal and fit of the LLR prior (S2-5, issue #11).

Usage:
    .venv\Scripts\python.exe scripts\temporal_analysis.py [--mine-only] [--skip-mine]

Everything here uses `posts_train` only (never dev/test posts), both tracks:
1. Hard negatives: train posts are embedded with mE5-large (`both` variant, `query: ` prefix, fp16,
   max_seq_length 512, same settings as run_dense.py) into
   cache/intfloat--multilingual-e5-large/train_dev_sets/both_posts_train/ and searched against the
   existing cached `both` fact-check embeddings (read-only), restricted to each post's task pool
   (mono: language pool, cross: crosslingual pool). The top-50 non-gold ids per post are saved to
   cache/intfloat--multilingual-e5-large/train_dev_sets/train_hardneg/<track>.json (gitignored;
   S2-2 fine-tuning can reuse them).
2. Delta t = post time - fact-check time in days (earliest valid instance timestamp each) for gold
   pairs, random pairs (fixed seed) and hard negatives; quantile / fraction tables per track and
   per mono language.
3. Fit of the LLR prior per track (gold vs top-50 hard negatives) -> results/temporal/llr_prior.json
   and the histogram data -> results/temporal/delta_hist.json (aggregates only).

Outputs (aggregates only): results/temporal/{train_stats.json,delta_hist.json,llr_prior.json,train_tables.md}.
"""

import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from src.data import fc_text, load_pairs, load_split, post_text  # noqa: E402
from src.retrieval.dense import (  # noqa: E402
    DEFAULT_MODEL, PASSAGE_PREFIX, QUERY_PREFIX, DenseEncoder, EmbeddingStore, model_slug, search, seed_everything,
)
from src.temporal import (  # noqa: E402
    DAY, DEFAULT_EDGES, LLRPrior, delta_days, earliest_timestamp, histogram, instance_timestamps, signed_log,
    times_from_frame,
)

SEED = 42
VARIANT = "both"
SPLIT_DIR = os.path.join(ROOT, "data", "raw", "semeval2025_task7_data", "train_dev_sets")
CACHE = os.path.join(ROOT, "cache", model_slug(DEFAULT_MODEL), "train_dev_sets")
HN_DIR = os.path.join(CACHE, "train_hardneg")
OUT = os.path.join(ROOT, "results", "temporal")
HN_TOP = 50  # saved per post
HN_K_REPORT = 10  # hard negatives used in the analysis tables
N_RANDOM = 10  # random fact-checks per post
QS = (5, 25, 50, 75, 95)
BATCH = 4000


def train_units(tasks):
    """{track: [{lang, post_ids, pool}]} from `posts_train` and the task pools."""
    mono = [{"lang": lang, "post_ids": [int(p) for p in t["posts_train"]], "pool": [int(x) for x in t["fact_checks"]]}
            for lang, t in sorted(tasks["monolingual"].items())]
    c = tasks["crosslingual"]
    cross = [{"lang": "cross", "post_ids": [int(p) for p in c["posts_train"]], "pool": [int(x) for x in c["fact_checks"]]}]
    return {"monolingual": mono, "crosslingual": cross}


def gold_for(units, pairs):
    """{post_id: set(fc_id)} restricted to the train posts of `units`."""
    ids = {p for u in units for p in u["post_ids"]}
    g = {}
    for p, f in zip(pairs["post_id"], pairs["fact_check_id"]):
        if int(p) in ids:
            g.setdefault(int(p), set()).add(int(f))
    return g


def mine(posts, fcs, units_by_track, gold_by_track):
    """Embed train posts into a new cache dir and save the top-HN_TOP non-gold neighbours per post."""
    seed_everything(SEED)
    fc_store = EmbeddingStore(os.path.join(CACHE, VARIANT), DEFAULT_MODEL, 512, PASSAGE_PREFIX)
    fc_row = {int(i): r for r, i in enumerate(fc_store.ids)}
    post_ids = sorted({p for us in units_by_track.values() for u in us for p in u["post_ids"]})
    encoder = DenseEncoder(DEFAULT_MODEL, 512, 32)
    store = EmbeddingStore(os.path.join(CACHE, f"{VARIANT}_posts_train"), DEFAULT_MODEL, 512, QUERY_PREFIX)
    t0 = time.time()
    for s in range(0, len(post_ids), BATCH):
        ids = post_ids[s:s + BATCH]
        store.get(encoder, ids, [QUERY_PREFIX + post_text(posts.loc[p], VARIANT) for p in ids], VARIANT, log=lambda m: None)
        print(f"embedded {min(s + BATCH, len(post_ids))}/{len(post_ids)} train posts ({time.time() - t0:.0f}s)", flush=True)
    emb_row = {int(i): r for r, i in enumerate(store.ids)}
    os.makedirs(HN_DIR, exist_ok=True)
    for track, units in units_by_track.items():
        gold = gold_by_track[track]
        hn = {}
        for u in units:
            pool = u["pool"]
            miss = [f for f in pool if f not in fc_row]
            if miss:
                raise RuntimeError(f"{len(miss)} pool fact-checks lack a cached embedding")
            q = store.emb[[emb_row[p] for p in u["post_ids"]]]
            ranked = search(q, fc_store.emb[[fc_row[f] for f in pool]], pool, HN_TOP + 20)
            for p, r in zip(u["post_ids"], ranked):
                g = gold.get(p, set())
                hn[str(p)] = [int(f) for f in r if f not in g][:HN_TOP]
        with open(os.path.join(HN_DIR, f"{track}.json"), "w", encoding="utf-8") as f:
            json.dump(hn, f)
        print(f"{track}: saved hard negatives for {len(hn)} posts", flush=True)


def quantiles(a):
    return {f"q{q}": float(np.percentile(a, q)) for q in QS} if len(a) else {f"q{q}": None for q in QS}


def summarize(dt):
    """Aggregate statistics of an array of delta t (days, NaN = missing timestamp on either side)."""
    dt = np.asarray(dt, dtype=np.float64)
    ok = dt[np.isfinite(dt)]
    n = len(dt)
    out = {"n": n, "n_missing": int(n - len(ok)), "missing_rate": float((n - len(ok)) / n) if n else None,
           "n_valid": int(len(ok)), **quantiles(ok)}
    if len(ok):
        out["frac_negative"] = float((ok < 0).mean())
        for w in (7, 30, 365):
            out[f"frac_within_{w}d"] = float((np.abs(ok) <= w).mean())
    return out


def pair_dts(pairs_iter, post_time, fc_time):
    return np.array([np.nan if (d := delta_days(post_time.get(p), fc_time.get(f))) is None else d for p, f in pairs_iter])


def random_pairs(units, gold, rng):
    out = []
    for u in units:
        pool = u["pool"]
        for p in u["post_ids"]:
            g = gold.get(p, set())
            got = 0
            while got < N_RANDOM:
                f = pool[rng.randrange(len(pool))]
                if f not in g:
                    out.append((p, f))
                    got += 1
    return out


def timestamp_quality(posts, fcs, ids_posts, ids_fcs):
    """Missing / out-of-range timestamp counts and min-vs-max spread for the given ids."""
    res = {}
    for name, df, ids in (("posts", posts, ids_posts), ("fact_checks", fcs, ids_fcs)):
        n = n_none = n_no_valid = n_multi = n_spread = 0
        for i in ids:
            inst = df.at[i, "instances"]
            n += 1
            raw_has = isinstance(inst, (list, tuple)) and any(isinstance(x, (list, tuple)) and x and x[0] is not None for x in inst)
            valid = instance_timestamps(inst)
            if not raw_has:
                n_none += 1
            if not valid:
                n_no_valid += 1
            if len(valid) > 1:
                n_multi += 1
                if (max(valid) - min(valid)) / DAY > 30:
                    n_spread += 1
        res[name] = {"n": n, "n_no_raw_timestamp": n_none, "n_no_valid_timestamp": n_no_valid,
                     "n_out_of_range_only": n_no_valid - n_none, "n_multi_instance": n_multi,
                     "n_min_max_differ_gt30d": n_spread}
    return res


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def stat_row(label, s):
    q = [fmt(s[f"q{q}"]) for q in QS]
    if not s["n_valid"]:
        return f"| {label} | {s['n']} | {s['n_missing']} | - | - | - | - | - | - | - | - | - |"
    return (f"| {label} | {s['n']} | {s['missing_rate']:.1%} | " + " | ".join(q)
            + f" | {s['frac_negative']:.1%} | {s['frac_within_7d']:.1%} | {s['frac_within_30d']:.1%} | {s['frac_within_365d']:.1%} |")


TABLE_HEAD = ("| group | n pairs | missing | q5 | q25 | q50 | q75 | q95 | dt<0 | within 7d | within 30d | within 365d |\n"
              "|---|---|---|---|---|---|---|---|---|---|---|---|")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mine-only", action="store_true")
    ap.add_argument("--skip-mine", action="store_true", help="reuse the saved hard negatives")
    args = ap.parse_args()

    posts, fcs, tasks, _ = load_split(SPLIT_DIR)
    pairs = load_pairs(SPLIT_DIR)["pairs.csv"]
    units_by_track = train_units(tasks)
    gold_by_track = {t: gold_for(us, pairs) for t, us in units_by_track.items()}

    if not args.skip_mine and not all(os.path.isfile(os.path.join(HN_DIR, f"{t}.json")) for t in units_by_track):
        mine(posts, fcs, units_by_track, gold_by_track)
    if args.mine_only:
        return

    post_time, fc_time = times_from_frame(posts), times_from_frame(fcs)
    post_time_max, fc_time_max = times_from_frame(posts, "max"), times_from_frame(fcs, "max")
    rng = random.Random(SEED)
    stats = {"seed": SEED, "n_random_per_post": N_RANDOM, "hard_neg_k_report": HN_K_REPORT, "hard_neg_k_fit": HN_TOP, "tracks": {}}
    hist = {"edges": DEFAULT_EDGES.tolist(), "scale": "sign(dt)*ln(1+|dt|), dt in days", "tracks": {}}
    prior_out = {"provenance": {
        "split": "posts_train only (tasks.json), gold from pairs.csv restricted to those posts",
        "negatives": f"top-{HN_TOP} non-gold mE5-large (both) neighbours within the post's task pool",
        "edges": "signed log scale, 40 bins of width 0.5 on [-10, 10]", "seed": SEED, "feature": "log p_gold(x) - log p_hardneg(x)",
        "missing_timestamp": 0.0, "date": "2026-11-29"}, "tracks": {}}
    md = []
    for track, units in units_by_track.items():
        gold = gold_by_track[track]
        with open(os.path.join(HN_DIR, f"{track}.json"), encoding="utf-8") as f:
            hn = {int(p): v for p, v in json.load(f).items()}
        ids_posts = sorted({p for u in units for p in u["post_ids"]})
        gold_pairs = [(p, f) for p in ids_posts for f in sorted(gold.get(p, ()))]
        rnd = random_pairs(units, gold, rng)
        hn_pairs = [(p, f) for p in ids_posts for f in hn[p][:HN_K_REPORT]]
        hn_fit = [(p, f) for p in ids_posts for f in hn[p][:HN_TOP]]
        dts = {"gold": pair_dts(gold_pairs, post_time, fc_time), "random": pair_dts(rnd, post_time, fc_time),
               "hardneg_top10": pair_dts(hn_pairs, post_time, fc_time)}
        dt_fit = pair_dts(hn_fit, post_time, fc_time)
        ids_fcs = sorted({f for _, f in gold_pairs} | {f for _, f in hn_fit})
        ts = {"quality": timestamp_quality(posts, fcs, ids_posts, ids_fcs),
              "gold_dt_max_vs_min": summarize(pair_dts(gold_pairs, post_time_max, fc_time_max))}
        ts["gold_dt_min_vs_max_diff_gt30d"] = int(np.sum(np.abs(
            pair_dts(gold_pairs, post_time_max, fc_time_max) - dts["gold"]) > 30))
        tr = {"n_posts": len(ids_posts), "n_posts_with_gold": len(gold), "groups": {k: summarize(v) for k, v in dts.items()},
              "hardneg_top50": summarize(dt_fit), **ts}
        # gold per mono language
        if track == "monolingual":
            per = {}
            for u in units:
                gp = [(p, f) for p in u["post_ids"] for f in sorted(gold.get(p, ()))]
                per[u["lang"]] = summarize(pair_dts(gp, post_time, fc_time))
            tr["gold_per_language"] = per
        stats["tracks"][track] = tr

        edges = DEFAULT_EDGES
        h = {k: histogram(signed_log(v), edges) for k, v in dts.items()}
        h["hardneg_top50"] = histogram(signed_log(dt_fit), edges)
        hist["tracks"][track] = {k: {"counts": v.astype(int).tolist(), "density": (v / max(v.sum(), 1)).round(6).tolist()}
                                 for k, v in h.items()}
        prior = LLRPrior.fit(dts["gold"], dt_fit, meta={"track": track})
        prior_out["tracks"][track] = prior.to_dict()

        md.append(f"### {track}\n\n{TABLE_HEAD}")
        for k, lab in (("gold", "gold"), ("random", f"random ({N_RANDOM}/post)"), ("hardneg_top10", "hard neg top-10")):
            md.append(stat_row(lab, tr["groups"][k]))
        md.append(stat_row("hard neg top-50 (LLR fit)", tr["hardneg_top50"]))
        if track == "monolingual":
            md.append("")
            md.append("Gold pairs per language:\n\n" + TABLE_HEAD)
            for lang, s in tr["gold_per_language"].items():
                md.append(stat_row(lang, s))
        q = tr["quality"]
        md.append("\nTimestamp quality (train posts and the fact-checks of their gold / hard-negative pairs):\n\n"
                  "| table | n | no raw timestamp | no valid timestamp | out-of-range only | multi-instance | min vs max differ > 30d |\n|---|---|---|---|---|---|---|")
        for name, v in q.items():
            md.append(f"| {name} | {v['n']} | {v['n_no_raw_timestamp']} | {v['n_no_valid_timestamp']} | {v['n_out_of_range_only']} | {v['n_multi_instance']} | {v['n_min_max_differ_gt30d']} |")
        md.append("")

    os.makedirs(OUT, exist_ok=True)
    for name, obj in (("train_stats.json", stats), ("delta_hist.json", hist), ("llr_prior.json", prior_out)):
        with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, indent=1)
    with open(os.path.join(OUT, "train_tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
