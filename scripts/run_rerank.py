r"""Rerank the top-N candidates of a fusion run with a cross-encoder (S2-3, issue #9).

Usage:
    .venv\Scripts\python.exe scripts\run_rerank.py --config configs\rerank_mono_dev_eng_n50_ce.yaml
    .venv\Scripts\python.exe scripts\run_rerank.py --sweep configs\sweeps\rerank_mono_dev.yaml [--write-configs]
    .venv\Scripts\python.exe scripts\run_rerank.py --latency configs\rerank_mono_dev_eng_n100_ce.yaml [--posts 50]
    .venv\Scripts\python.exe scripts\run_rerank.py --summary

Config keys: run_name, data_dir, track, eval_split (official release only); `candidates` (a run
whose results/<run>/predictions.json holds the candidate lists, e.g. the best S2-1 fusion run);
text_variant (eng|orig|both, texts fed to the cross-encoder); model (HF id, default
BAAI/bge-reranker-v2-m3), model_label, max_length (512), batch_size (16); rerank_n (N); method
(ce | rrf | interp) with rrf_k / w_ce / w_fusion (rrf) or alpha (interp); k (10); top_n (100).

Pair scores are cached in cache/rerank/<model>_L<max_length>/<split dir>/<variant>/scores.jsonl
(gitignored), so the N = 20/50/100 runs and all methods over the same candidates score each pair
once; a sweep runs the largest N first. Outputs as for the other runners: results/<run>/metrics.json
(with candidate recall S@N of the input lists and scoring statistics), predictions.json (gitignored)
and one row in results/results.md.

--latency measures per-post wall-clock reranking time for N = 20/50/100 on a fixed sample of posts
(one post at a time, no cache, as in an interactive demo) and writes
results/rerank_latency_<track>_<split>.json. --summary writes results/rerank_dev_ablation.md from
every rerank_*_dev_* metrics.json and picks the best variant per track on dev (S@10, tie-break MRR).

eval_split test is refused unless --allow-test is passed (final frozen configuration only).
"""

import argparse
import glob
import json
import os
import random
import statistics
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import yaml  # noqa: E402

from run_bm25 import resolve, update_results_table  # noqa: E402
from src.checks import assert_predictions_in_pool  # noqa: E402
from src.data import eval_units, fc_text, load_reference, load_split, post_text  # noqa: E402
from src.evaluate import evaluate, official_score, save_predictions  # noqa: E402
from src.rerank.cross_encoder import (  # noqa: E402
    DEFAULT_MODEL,
    METHODS,
    CrossEncoderScorer,
    ScoreStore,
    rerank_all,
    score_pairs,
    store_dir,
)

NS = (20, 50, 100)
LATENCY_SEED = 42


def load_candidates(run):
    with open(resolve(os.path.join("results", run, "predictions.json")), encoding="utf-8") as f:
        return json.load(f)


def load_official(cfg):
    """(posts, fcs, units, gold, post_langs) of an official-release config."""
    split_dir = resolve(cfg["data_dir"])
    posts, fcs, _, failures = load_split(split_dir)
    if failures:
        print(f"WARNING: {len(failures)} unparsable cells (set to '')")
    units = eval_units(split_dir, cfg["track"], cfg["eval_split"])
    gold = {p: set(v) for p, v in load_reference(split_dir, cfg["track"]).items()}
    post_langs = {p: u["lang"] for u in units for p in u["post_ids"]}
    return posts, fcs, units, gold, post_langs


def method_params(cfg):
    m = cfg.get("method", "ce")
    if m not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {m!r}")
    if m == "rrf":
        return {"method": m, "rrf_k": int(cfg.get("rrf_k", 60)), "w_ce": float(cfg.get("w_ce", 1.0)),
                "w_fusion": float(cfg.get("w_fusion", 1.0))}
    if m == "interp":
        return {"method": m, "alpha": float(cfg.get("alpha", 0.5))}
    return {"method": m}


def check_candidates(cands, units, n, top_n):
    """Candidate lists must be valid for the units and at least top_n (>= n) deep for every post."""
    if n > top_n:
        raise ValueError(f"rerank_n={n} exceeds top_n={top_n}")
    assert_predictions_in_pool(cands, units)
    short = [p for p, fcs in cands.items() if len(fcs) < top_n]
    if short:
        raise ValueError(f"{len(short)} candidate lists are shorter than top_n={top_n}, e.g. post {short[0]}")


def _scores(preds, gold, post_langs, track, k):
    m = evaluate(preds, gold, post_langs, k=k)
    if track == "monolingual":
        return official_score(m, track), m["macro_mrr"], m
    return m["s_at_k"], m["mrr"], m


def run_one(cfg, allow_test=False, scorer=None, data=None):
    split = cfg["eval_split"]
    if split == "test" and not allow_test:
        raise SystemExit("refusing to rerank on the test split (final frozen config only; pass --allow-test)")
    track, variant = cfg["track"], cfg["text_variant"]
    n, top_n, k = int(cfg["rerank_n"]), int(cfg.get("top_n", 100)), int(cfg.get("k", 10))
    params = method_params(cfg)
    model = cfg.get("model", DEFAULT_MODEL)
    max_len = int(cfg.get("max_length", 512))

    posts, fcs, units, gold, post_langs = data if data is not None else load_official(cfg)
    cands = {str(p): [int(f) for f in v][:top_n] for p, v in load_candidates(cfg["candidates"]).items()}
    check_candidates(cands, units, n, top_n)

    t0 = time.time()
    ptext = {p: post_text(posts.loc[int(p)], variant) for p in cands}
    need = sorted({f for v in cands.values() for f in v[:n]})
    ftext = {f: fc_text(fcs.loc[f], variant) for f in need}
    items = [(p, f, ptext[p], ftext[f]) for p, v in cands.items() for f in v[:n]]
    print(f"{cfg['run_name']}: {len(cands)} posts x top-{n} = {len(items)} pairs "
          f"(texts built in {time.time() - t0:.1f}s)", flush=True)

    split_name = os.path.basename(os.path.normpath(resolve(cfg["data_dir"])))
    store = ScoreStore(store_dir(ROOT, model, max_len, split_name, variant), model, max_len)
    if scorer is None:
        scorer = CrossEncoderScorer(model, max_len, int(cfg.get("batch_size", 16)))
    scores, sinfo = score_pairs(scorer, store, items)

    t0 = time.time()
    preds = rerank_all(cands, scores, n, **params)
    rerank_s = time.time() - t0
    assert_predictions_in_pool(preds, units)

    headline, mrr, metrics = _scores(preds, gold, post_langs, track, k)
    macro = metrics.get("macro_avg_s_at_k") if track == "monolingual" else None
    cand_recall = {f"s_at_{kk}": _scores(cands, gold, post_langs, track, kk)[0] for kk in NS}
    cand_s10, cand_mrr, _ = _scores(cands, gold, post_langs, track, k)

    run_name, label = cfg["run_name"], cfg.get("model_label", "bge-reranker-v2-m3")
    pool = "per-language" if track == "monolingual" else "all"
    out_dir = resolve(os.path.join("results", run_name))
    os.makedirs(out_dir, exist_ok=True)
    per_pair = sinfo["score_s"] / sinfo["n_scored"] if sinfo["n_scored"] else None
    record = {
        "run_name": run_name, "model": label, "model_id": model, "text_variant": variant,
        "pool": pool, "split": split, "track": track,
        "candidates": cfg["candidates"], "rerank_n": n, "params": params,
        "headline_s_at_10": headline, "headline_mrr_at_10": mrr,
        "headline_note": "monolingual: mean over languages; crosslingual: micro over posts",
        "candidates_s_at_10": cand_s10, "candidates_mrr_at_10": cand_mrr,
        "candidate_recall": cand_recall,
        "metrics": metrics,
        "scoring": {**sinfo, "s_per_scored_pair": per_pair, "device": getattr(scorer, "device", None)},
        "timing": {"rerank_s": rerank_s},
        "config": cfg,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    save_predictions(preds, os.path.join(out_dir, "predictions.json"), k=top_n)
    update_results_table(resolve(os.path.join("results", "results.md")), run_name, variant, pool, split,
                         track, headline, mrr, macro, model=label)
    print(f"{run_name}: S@10={headline:.4f} MRR={mrr:.4f} (candidates S@10={cand_s10:.4f}, "
          f"S@{n}={cand_recall.get(f's_at_{n}', float('nan')):.4f})", flush=True)
    return record


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def _method_tag(m):
    if m["method"] == "rrf":
        return f"rrf_k{m.get('rrf_k', 60)}_wce{m.get('w_ce', 1.0)}"
    if m["method"] == "interp":
        return f"interp_a{m.get('alpha', 0.5)}"
    return "ce"


def expand_sweep(sw):
    """One config per (text_variant, N, method); largest N first so later runs hit the score cache."""
    cfgs = []
    for variant in sw.get("text_variants", ["eng"]):
        for n in sorted(sw["ns"], reverse=True):
            for m in sw["methods"]:
                cfg = {"run_name": f"{sw['name_prefix']}_{variant}_n{n}_{_method_tag(m)}", **sw["base"],
                       "text_variant": variant, "rerank_n": int(n), **m}
                cfgs.append(cfg)
    return cfgs


# ---------------------------------------------------------------------------
# Latency (demo-style, one post at a time)
# ---------------------------------------------------------------------------

def measure_latency(cfg, n_posts=50, ns=NS, scorer=None, data=None):
    track, variant, split = cfg["track"], cfg["text_variant"], cfg["eval_split"]
    if split == "test":
        raise SystemExit("latency is measured on dev only")
    model = cfg.get("model", DEFAULT_MODEL)
    max_len = int(cfg.get("max_length", 512))
    posts, fcs, _, _, _ = data if data is not None else load_official(cfg)
    cands = load_candidates(cfg["candidates"])
    ids = sorted(cands, key=int)
    random.Random(LATENCY_SEED).shuffle(ids)
    ids = ids[:n_posts]
    short = [p for p in ids if len(cands[p]) < max(ns)]
    if short:
        raise ValueError(f"{len(short)} sampled candidate lists are shorter than max N={max(ns)}, "
                         f"e.g. post {short[0]}; the latency row would time fewer pairs than N")
    if scorer is None:
        scorer = CrossEncoderScorer(model, max_len, int(cfg.get("batch_size", 16)))
    # warm-up: load the model and run one batch so the first timed post does not pay for it
    p0 = ids[0]
    scorer.score([(post_text(posts.loc[int(p0)], variant), fc_text(fcs.loc[int(f)], variant)) for f in cands[p0][:4]])
    scorer.sync()
    out = {"track": track, "split": split, "text_variant": variant, "model": model, "max_length": max_len,
           "batch_size": int(cfg.get("batch_size", 16)), "device": getattr(scorer, "device", None),
           "n_posts": len(ids), "seed": LATENCY_SEED, "note": "wall clock per post: building the pair texts "
           "plus scoring its top-N pairs, no cache, one post at a time", "per_n": {}}
    try:
        import torch

        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    for n in ns:
        times, n_pairs = [], []
        for p in ids:
            t0 = time.perf_counter()
            pt = post_text(posts.loc[int(p)], variant)
            pairs = [(pt, fc_text(fcs.loc[int(f)], variant)) for f in cands[p][:n]]
            scorer.score(pairs)
            scorer.sync()
            times.append(time.perf_counter() - t0)
            n_pairs.append(len(pairs))
        times.sort()
        out["per_n"][str(n)] = {"mean_s": statistics.fmean(times), "median_s": statistics.median(times),
                                "p90_s": times[min(len(times) - 1, int(0.9 * len(times)))], "max_s": times[-1],
                                "pairs_per_post": sorted(set(n_pairs))}
        print(f"  N={n}: mean {out['per_n'][str(n)]['mean_s']:.3f}s  median {out['per_n'][str(n)]['median_s']:.3f}s "
              f"per post", flush=True)
    tok = "mono" if track == "monolingual" else "cross"
    path = resolve(os.path.join("results", f"rerank_latency_{tok}_{split}.json"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {path}")
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _params_str(p):
    if p["method"] == "rrf":
        return f"k={p['rrf_k']}, w_ce={p['w_ce']}, w_f={p['w_fusion']}"
    if p["method"] == "interp":
        return f"alpha={p['alpha']}"
    return "-"


def write_summary(results_dir=None, out_path=None):
    """results/rerank_dev_ablation.md from all rerank_*_dev_* runs; returns {track: best record}."""
    results_dir = results_dir or resolve("results")
    out_path = out_path or os.path.join(results_dir, "rerank_dev_ablation.md")
    recs = []
    for path in sorted(glob.glob(os.path.join(results_dir, "rerank_*_dev_*", "metrics.json"))):
        with open(path, encoding="utf-8") as f:
            recs.append(json.load(f))
    if not recs:
        raise SystemExit("no rerank_*_dev_* runs in results/")
    lines = ["# S2-3 cross-encoder reranking, dev ablation", "",
             "Generated by `scripts/run_rerank.py --summary` from `results/rerank_*_dev_*/metrics.json` "
             "(dev only, nothing on test). The top-N of the candidate run is reranked, ranks N+1..100 keep "
             "the fused order. Monolingual S@10/MRR are macro means over languages, crosslingual are micro "
             "over posts. `cand S@N` is the recall of the candidate lists at depth N (the ceiling for S@10 "
             "gains from reranking the head).", ""]
    best = {}
    for track in ("monolingual", "crosslingual"):
        rs = [r for r in recs if r["track"] == track]
        if not rs:
            continue
        rs.sort(key=lambda r: (r["text_variant"], r["rerank_n"], r["params"]["method"], _params_str(r["params"])))
        b = max(rs, key=lambda r: (r["headline_s_at_10"], r["headline_mrr_at_10"]))
        best[track] = b
        ref = rs[0]
        lines += [f"## {track} (candidates `{ref['candidates']}`: S@10 {ref['candidates_s_at_10']:.4f}, "
                  f"MRR {ref['candidates_mrr_at_10']:.4f})", "",
                  "| run | variant | N | method | params | S@10 | MRR@10 | delta S@10 | delta MRR | cand S@N | new pairs/s |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            sc = r["scoring"]
            rate = f"{1 / sc['s_per_scored_pair']:.0f}" if sc.get("s_per_scored_pair") else "cached"
            mark = " **(best)**" if r is b else ""
            lines.append(
                f"| {r['run_name']}{mark} | {r['text_variant']} | {r['rerank_n']} | {r['params']['method']} | "
                f"{_params_str(r['params'])} | {r['headline_s_at_10']:.4f} | {r['headline_mrr_at_10']:.4f} | "
                f"{r['headline_s_at_10'] - r['candidates_s_at_10']:+.4f} | "
                f"{r['headline_mrr_at_10'] - r['candidates_mrr_at_10']:+.4f} | "
                f"{r['candidate_recall'].get('s_at_' + str(r['rerank_n']), float('nan')):.4f} | {rate} |")
        lines.append("")
    lines += ["## Best variant per track (chosen on dev S@10, tie-break MRR)", "",
              "| track | best run | S@10 | MRR@10 | candidates S@10 | delta S@10 |", "|---|---|---|---|---|---|"]
    for track, b in best.items():
        lines.append(f"| {track} | {b['run_name']} | {b['headline_s_at_10']:.4f} | {b['headline_mrr_at_10']:.4f} | "
                     f"{b['candidates_s_at_10']:.4f} | {b['headline_s_at_10'] - b['candidates_s_at_10']:+.4f} |")
    lines.append("")
    lat = sorted(glob.glob(os.path.join(results_dir, "rerank_latency_*_dev.json")))
    if lat:
        lines += ["## Runtime per post (for the demo, S2-7)", "",
                  "Wall clock per post, one post at a time, no cache (`--latency`).", "",
                  "| track | device | N | mean s | median s | p90 s |", "|---|---|---|---|---|---|"]
        for path in lat:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            dev = d.get("gpu") or d.get("device")
            for n, v in d["per_n"].items():
                lines.append(f"| {d['track']} | {dev} | {n} | {v['mean_s']:.3f} | {v['median_s']:.3f} | {v['p90_s']:.3f} |")
        lines.append("")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print(f"wrote {out_path}")
    for track, b in best.items():
        print(f"best {track}: {b['run_name']} S@10={b['headline_s_at_10']:.4f}")
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--config")
    g.add_argument("--sweep")
    g.add_argument("--latency", metavar="CONFIG")
    g.add_argument("--summary", action="store_true")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--write-configs", action="store_true", help="with --sweep: only write the expanded configs")
    ap.add_argument("--posts", type=int, default=50, help="with --latency: number of dev posts")
    args = ap.parse_args()
    if args.summary:
        write_summary()
        return
    if args.config or args.latency:
        with open(resolve(args.config or args.latency), encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if args.config:
            run_one(cfg, args.allow_test)
        else:
            measure_latency(cfg, args.posts)
        return
    run_sweep(args.sweep, args.allow_test, args.write_configs)


def run_sweep(sweep_path, allow_test=False, write_configs=False):
    with open(resolve(sweep_path), encoding="utf-8") as f:
        cfgs = expand_sweep(yaml.safe_load(f))
    # validate the whole sweep before anything is written to configs/
    if any(cfg["eval_split"] == "test" for cfg in cfgs) and not allow_test:
        raise SystemExit("refusing a sweep on the test split (final frozen config only; pass --allow-test)")
    # one sweep = one model, one data split and one candidate run: data and the scorer are shared
    keys = ("model", "max_length", "batch_size", "data_dir", "track", "eval_split", "candidates")
    mixed = [key for key in keys if len({cfg.get(key) for cfg in cfgs}) > 1]
    if mixed:
        raise SystemExit(f"a sweep must use one value of {mixed}")
    for cfg in cfgs:
        with open(resolve(os.path.join("configs", cfg["run_name"] + ".yaml")), "w", encoding="utf-8", newline="\n") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"wrote {len(cfgs)} configs to configs/")
    if not write_configs:
        c0 = cfgs[0]
        scorer = CrossEncoderScorer(c0.get("model", DEFAULT_MODEL), int(c0.get("max_length", 512)),
                                    int(c0.get("batch_size", 16)))
        data = load_official(c0)
        for cfg in cfgs:
            run_one(cfg, allow_test, scorer=scorer, data=data)


if __name__ == "__main__":
    main()
