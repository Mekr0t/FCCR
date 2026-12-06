r"""S2-6c (issue #33): cross-encoder reranking as the fix for the TOPIC error category.

Usage (HF_HUB_OFFLINE=1; the reranker is in the local HF cache):
    .venv\Scripts\python.exe scripts\run_error_fix.py estimate [--bench 200]
    .venv\Scripts\python.exe scripts\run_error_fix.py tune
    .venv\Scripts\python.exe scripts\run_error_fix.py heldout
    .venv\Scripts\python.exe scripts\run_error_fix.py diagnose

Protocol: results/error_analysis/fix_plan.md (written before any scoring).
- `estimate`: counts the pairs `tune` needs (analysis-half posts only) and, with --bench, scores a random
  sample of pairs to measure throughput.
- `tune`: base and every grid config (text_variant x rerank_n x alpha, method interp) on the analysis half
  of dev; writes fix/tune.json, tune.md and selected.json. Held-out posts are never scored.
- `heldout`: only the selected config of each track, on the held-out half, base vs fix; refuses without
  selected.json and refuses to overwrite heldout.json (once only). There is no --force.
- `diagnose`: adjudicated cases (analysis half): per category, how many have a gold fact-check in the top 10
  of the base vs the selected fix (cached scores only).
Ids and aggregates only; no dataset text is written or printed. Never touches the test split.
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import yaml  # noqa: E402

from run_bm25 import resolve, update_results_table  # noqa: E402
from run_rerank import _scores, check_candidates, load_candidates, load_official  # noqa: E402
from src.data import fc_text, post_text  # noqa: E402
from src.rerank.cross_encoder import (  # noqa: E402
    CrossEncoderScorer,
    ScoreStore,
    rerank_all,
    score_pairs,
    store_dir,
)

TRACKS = ("monolingual", "crosslingual")
TRACK_TOK = {"monolingual": "mono", "crosslingual": "cross"}
EPS = 1e-12


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested)
# ---------------------------------------------------------------------------

def load_halves(path):
    with open(resolve(path), encoding="utf-8") as f:
        d = json.load(f)
    analysis, heldout = {str(int(p)) for p in d["analysis"]}, {str(int(p)) for p in d["heldout"]}
    if analysis & heldout:
        raise ValueError("analysis and heldout halves overlap")
    return analysis, heldout


def restrict(cands, gold, post_langs, ids):
    """Keep only the posts in `ids` (string ids) in candidates, gold and post languages."""
    ids = set(ids)
    c = {p: v for p, v in cands.items() if str(p) in ids}
    g = {p: v for p, v in gold.items() if str(p) in ids}
    langs = {p: v for p, v in post_langs.items() if str(p) in ids}
    return c, g, langs


def grid_configs(grid):
    """All (variant, n, alpha) triples in grid order."""
    return [(v, int(n), float(a)) for v in grid["text_variants"] for n in grid["ns"] for a in grid["alphas"]]


def selection_key(row, variants):
    """Smaller is better: S@10 desc, MRR desc, N asc, alpha asc, variant order."""
    return (-round(row["s_at_10"] / EPS), -round(row["mrr_at_10"] / EPS), row["n"], row["alpha"],
            variants.index(row["variant"]))


def select_best(rows, variants):
    if not rows:
        raise ValueError("no configurations to select from")
    return min(rows, key=lambda r: selection_key(r, variants))


def paired_changes(base_preds, fix_preds, gold, k=10):
    """Posts newly in (no gold in base top-k, gold in fix top-k) and dropped out of (reverse) the top k."""
    gained, lost = [], []
    for p, g in gold.items():
        gs = {str(x) for x in g}
        b = any(str(f) in gs for f in base_preds.get(p, base_preds.get(str(p), []))[:k])
        x = any(str(f) in gs for f in fix_preds.get(p, fix_preds.get(str(p), []))[:k])
        if x and not b:
            gained.append(str(p))
        elif b and not x:
            lost.append(str(p))
    return {"newly_in_top10": len(gained), "dropped_out_of_top10": len(lost),
            "net": len(gained) - len(lost), "newly_in_ids": sorted(gained, key=int),
            "dropped_ids": sorted(lost, key=int)}


def check_heldout_allowed(out_dir):
    """The held-out evaluation needs selected.json and runs once (no overwrite)."""
    if not os.path.exists(os.path.join(out_dir, "selected.json")):
        raise SystemExit("refusing: selected.json is missing (run `tune` first)")
    if os.path.exists(os.path.join(out_dir, "heldout.json")):
        raise SystemExit("refusing: heldout.json already exists; the held-out half is evaluated exactly once")


class NoScorer:
    """Stand-in that fails when a pair is not cached (diagnose must not score anything)."""

    device = None

    def score(self, pairs, sort=True):
        raise RuntimeError("diagnose needs cached scores only; run `tune` first")

    def sync(self):
        pass


# ---------------------------------------------------------------------------
# Data / scoring
# ---------------------------------------------------------------------------

def load_track(cfg, track):
    """Everything for one track: dev data, candidate lists of the base run (top_n), units, gold, langs."""
    tcfg = {**cfg, "track": track}
    posts, fcs, units, gold, post_langs = load_official(tcfg)
    top_n = int(cfg.get("top_n", 100))
    cands = {str(p): [int(f) for f in v][:top_n] for p, v in load_candidates(cfg["base_runs"][track]).items()}
    check_candidates(cands, units, max(cfg["grid"]["ns"]), top_n)
    gold = {str(p): {int(f) for f in v} for p, v in gold.items()}
    post_langs = {str(p): v for p, v in post_langs.items()}
    return {"posts": posts, "fcs": fcs, "cands": cands, "gold": gold, "langs": post_langs}


def get_store(cfg, variant):
    split_name = os.path.basename(os.path.normpath(resolve(cfg["data_dir"])))
    return ScoreStore(store_dir(ROOT, cfg["model"], int(cfg["max_length"]), split_name, variant),
                      cfg["model"], int(cfg["max_length"]))


def pair_items(data, variant, cands, n):
    posts, fcs = data["posts"], data["fcs"]
    ptext = {p: post_text(posts.loc[int(p)], variant) for p in cands}
    need = sorted({f for v in cands.values() for f in v[:n]})
    ftext = {f: fc_text(fcs.loc[f], variant) for f in need}
    return [(p, f, ptext[p], ftext[f]) for p, v in cands.items() for f in v[:n]]


def score_variant(cfg, data, variant, cands, n, scorer):
    items = pair_items(data, variant, cands, n)
    scores, info = score_pairs(scorer, get_store(cfg, variant), items)
    return scores, info


def evaluate_preds(preds, data, gold, langs, track, k=10):
    headline, mrr, metrics = _scores(preds, gold, langs, track, k)
    return headline, mrr, metrics


def fix_preds(cands, scores, n, alpha):
    return rerank_all(cands, scores, n, method="interp", alpha=alpha)


def make_scorer(cfg):
    return CrossEncoderScorer(cfg["model"], int(cfg["max_length"]), int(cfg["batch_size"]))


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def load_cfg(path):
    with open(resolve(path), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg.get("eval_split") != "dev":
        raise SystemExit("S2-6c runs on dev only")
    return cfg


def cmd_estimate(cfg, bench):
    analysis, _ = load_halves(cfg["split_file"])
    nmax = max(cfg["grid"]["ns"])
    total, todo_all, sample = 0, 0, []
    for track in TRACKS:
        data = load_track(cfg, track)
        c, _, _ = restrict(data["cands"], data["gold"], data["langs"], analysis)
        for variant in cfg["grid"]["text_variants"]:
            items = pair_items(data, variant, c, nmax)
            store = get_store(cfg, variant)
            from src.rerank.cross_encoder import pair_hash
            todo = [it for it in items if store.lookup(it[0], it[1], pair_hash(it[2], it[3])) is None]
            print(f"{track} {variant}: {len(c)} posts, {len(items)} pairs, {len(todo)} not cached")
            total += len(items)
            todo_all += len(todo)
            sample += [(variant, it) for it in todo]
    print(f"TOTAL tune pairs {total}, not cached {todo_all}")
    if bench and sample:
        rng = random.Random(20261205)
        pick = rng.sample(sample, min(bench, len(sample)))
        scorer = make_scorer(cfg)
        scorer.score([(pick[0][1][2], pick[0][1][3])])  # warm-up
        t0 = time.time()
        scorer.score([(it[2], it[3]) for _, it in pick])
        scorer.sync()
        dt = time.time() - t0
        rate = len(pick) / dt
        print(f"throughput on {len(pick)} random uncached pairs: {rate:.1f} pairs/s; "
              f"estimated tune time for {todo_all} pairs: {todo_all / rate / 60:.1f} min")


def _row(variant, n, alpha, headline, mrr, metrics, track):
    row = {"variant": variant, "n": n, "alpha": alpha, "s_at_10": headline, "mrr_at_10": mrr}
    if track == "monolingual":
        row["per_language_s_at_10"] = {l: v["s_at_k"] for l, v in metrics["per_language"].items()}
    return row


def cmd_tune(cfg):
    out_dir = resolve(cfg["out_dir"])
    if os.path.exists(os.path.join(out_dir, "selected.json")):
        raise SystemExit("refusing: selected.json exists; the configuration is selected once")
    analysis, _ = load_halves(cfg["split_file"])
    variants, nmax = list(cfg["grid"]["text_variants"]), max(cfg["grid"]["ns"])
    scorer = make_scorer(cfg)
    result, selected = {}, {}
    t_start = time.time()
    for track in TRACKS:
        data = load_track(cfg, track)
        c, g, langs = restrict(data["cands"], data["gold"], data["langs"], analysis)
        hb, mb, metb = evaluate_preds(c, data, g, langs, track)
        base = _row("base", 0, 0.0, hb, mb, metb, track)
        base["n_posts"] = metb["n_posts"]
        rows = []
        for variant in variants:
            print(f"[{track}] scoring variant {variant} (top-{nmax}, analysis half)", flush=True)
            scores, info = score_variant(cfg, data, variant, c, nmax, scorer)
            print(f"  {info}", flush=True)
            for v, n, a in grid_configs({**cfg["grid"], "text_variants": [variant]}):
                h, m, met = evaluate_preds(fix_preds(c, scores, n, a), data, g, langs, track)
                rows.append(_row(v, n, a, h, m, met, track))
        best = select_best(rows, variants)
        result[track] = {"base": base, "rows": rows, "selected": {k: best[k] for k in ("variant", "n", "alpha")}}
        selected[track] = {**result[track]["selected"], "analysis_s_at_10": best["s_at_10"],
                           "analysis_mrr_at_10": best["mrr_at_10"], "base_analysis_s_at_10": hb,
                           "base_analysis_mrr_at_10": mb}
    os.makedirs(out_dir, exist_ok=True)
    meta = {"split": "dev analysis half", "base_runs": cfg["base_runs"], "model": cfg["model"],
            "max_length": cfg["max_length"], "method": cfg["method"], "grid": cfg["grid"],
            "runtime_s": time.time() - t_start}
    with open(os.path.join(out_dir, "tune.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, **result}, f, indent=2)
    with open(os.path.join(out_dir, "selected.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, **selected}, f, indent=2)
    write_tune_md(os.path.join(out_dir, "tune.md"), meta, result)
    for t in TRACKS:
        print(t, "base", f"{result[t]['base']['s_at_10']:.4f}/{result[t]['base']['mrr_at_10']:.4f}", "selected",
              selected[t])


def write_tune_md(path, meta, result):
    lines = ["# S2-6c tuning on the analysis half of dev", "",
             "Generated by `scripts/run_error_fix.py tune`. Reranker `" + meta["model"] + "`, method interp "
             "(alpha = weight of the cross-encoder), only analysis-half posts. S@10 / MRR@10: monolingual = macro mean "
             "over languages, crosslingual = micro over posts. Selection rule: `results/error_analysis/fix_plan.md` "
             "section 5.", ""]
    for track in TRACKS:
        r = result[track]
        sel = r["selected"]
        b = r["base"]
        lines += [f"## {track} (base `{meta['base_runs'][track]}`, {b['n_posts']} posts)", "",
                  "| config | variant | N | alpha | S@10 | MRR@10 | dS@10 | dMRR |", "|---|---|---|---|---|---|---|---|",
                  f"| base | - | - | - | {b['s_at_10']:.4f} | {b['mrr_at_10']:.4f} | - | - |"]
        for x in r["rows"]:
            mark = " **(selected)**" if (x["variant"], x["n"], x["alpha"]) == (sel["variant"], sel["n"], sel["alpha"]) else ""
            lines.append(f"| fix{mark} | {x['variant']} | {x['n']} | {x['alpha']} | {x['s_at_10']:.4f} | "
                         f"{x['mrr_at_10']:.4f} | {x['s_at_10'] - b['s_at_10']:+.4f} | {x['mrr_at_10'] - b['mrr_at_10']:+.4f} |")
        lines.append("")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def cmd_heldout(cfg):
    out_dir = resolve(cfg["out_dir"])
    check_heldout_allowed(out_dir)
    with open(os.path.join(out_dir, "selected.json"), encoding="utf-8") as f:
        selected = json.load(f)
    analysis, heldout = load_halves(cfg["split_file"])
    scorer = make_scorer(cfg)
    out = {"meta": {"split": "dev held-out half", "base_runs": cfg["base_runs"], "model": cfg["model"],
                    "max_length": cfg["max_length"], "method": cfg["method"]}}
    for track in TRACKS:
        s = selected[track]
        data = load_track(cfg, track)
        c, g, langs = restrict(data["cands"], data["gold"], data["langs"], heldout)
        assert not set(c) & analysis
        scores, info = score_variant(cfg, data, s["variant"], c, s["n"], scorer)
        fp = fix_preds(c, scores, s["n"], s["alpha"])
        hb, mb, metb = evaluate_preds(c, data, g, langs, track)
        hf, mf, metf = evaluate_preds(fp, data, g, langs, track)
        rec = {"selected": {k: s[k] for k in ("variant", "n", "alpha")}, "n_posts": metb["n_posts"],
               "base": {"s_at_10": hb, "mrr_at_10": mb, "metrics": metb},
               "fix": {"s_at_10": hf, "mrr_at_10": mf, "metrics": metf},
               "delta": {"s_at_10": hf - hb, "mrr_at_10": mf - mb},
               "paired": paired_changes(c, fp, g), "scoring": info}
        out[track] = rec
        print(f"{track}: base {hb:.4f}/{mb:.4f} fix {hf:.4f}/{mf:.4f} n={rec['n_posts']}")
        tok = TRACK_TOK[track]
        pool = "per-language" if track == "monolingual" else "all"
        for tag, preds, h, m, met, variant in (("base", c, hb, mb, metb, "rrf+llr"),
                                              ("fix", fp, hf, mf, metf, s["variant"])):
            run = f"s2-6c_{tok}_dev_heldout_{tag}"
            rd = resolve(os.path.join("results", run))
            os.makedirs(rd, exist_ok=True)
            with open(os.path.join(rd, "metrics.json"), "w", encoding="utf-8") as f:
                json.dump({"run_name": run, "split": "dev held-out half", "track": track,
                           "headline_s_at_10": h, "headline_mrr_at_10": m,
                           "headline_note": "monolingual: mean over languages; crosslingual: micro over posts",
                           "n_posts": met["n_posts"], "metrics": met, "base_run": cfg["base_runs"][track],
                           "fix": None if tag == "base" else rec["selected"], "model": cfg["model"]}, f, indent=2)
            label = cfg["base_runs"][track] if tag == "base" else \
                f"{cfg['model_label']} interp a={s['alpha']} N={s['n']}"
            update_results_table(resolve(os.path.join("results", "results.md")), run, variant, pool,
                                 "dev held-out half", track, h, m,
                                 met.get("macro_avg_s_at_k") if track == "monolingual" else None, model=label)
    with open(os.path.join(out_dir, "heldout.json"), "x", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    write_heldout_md(os.path.join(out_dir, "heldout.md"), out)


def write_heldout_md(path, out):
    lines = ["# S2-6c held-out evaluation (dev held-out half, evaluated once)", "",
             "Generated by `scripts/run_error_fix.py heldout`. Base = frozen final dev run restricted to the held-out "
             "posts; fix = cross-encoder interp rerank with the configuration selected on the analysis half. "
             "Monolingual headline = mean over languages, crosslingual = micro over posts.", ""]
    for track in TRACKS:
        r = out[track]
        s = r["selected"]
        lines += [f"## {track}: variant {s['variant']}, N={s['n']}, alpha={s['alpha']} ({r['n_posts']} posts)", "",
                  "| system | S@10 | MRR@10 |", "|---|---|---|",
                  f"| base | {r['base']['s_at_10']:.4f} | {r['base']['mrr_at_10']:.4f} |",
                  f"| fix | {r['fix']['s_at_10']:.4f} | {r['fix']['mrr_at_10']:.4f} |",
                  f"| delta | {r['delta']['s_at_10']:+.4f} | {r['delta']['mrr_at_10']:+.4f} |", ""]
        if track == "monolingual":
            lines += ["| language | n | base S@10 | fix S@10 | base MRR | fix MRR |", "|---|---|---|---|---|---|"]
            for l, v in r["base"]["metrics"]["per_language"].items():
                w = r["fix"]["metrics"]["per_language"][l]
                lines.append(f"| {l} | {v['n']} | {v['s_at_k']:.4f} | {w['s_at_k']:.4f} | {v['mrr']:.4f} | {w['mrr']:.4f} |")
            lines.append("")
        p = r["paired"]
        lines += [f"Paired changes: {p['newly_in_top10']} posts newly in the top 10, {p['dropped_out_of_top10']} "
                  f"dropped out of it (net {p['net']:+d}).", ""]
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def cmd_diagnose(cfg):
    out_dir = resolve(cfg["out_dir"])
    with open(os.path.join(out_dir, "selected.json"), encoding="utf-8") as f:
        selected = json.load(f)
    analysis, _ = load_halves(cfg["split_file"])
    labels = {}
    with open(resolve(cfg["adjudicated"]), encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            labels[row["case_id"]] = row["final_primary"]
    scorer = NoScorer()
    stats = defaultdict(Counter)
    for track in TRACKS:
        tok = TRACK_TOK[track]
        s = selected[track]
        data = load_track(cfg, track)
        c, g, langs = restrict(data["cands"], data["gold"], data["langs"], analysis)
        scores, _ = score_variant(cfg, data, s["variant"], c, s["n"], scorer)
        fp = fix_preds(c, scores, s["n"], s["alpha"])
        for cid, lab in labels.items():
            t, p = cid.split(":")
            if t != tok:
                continue
            assert p in analysis, cid
            gs = g[p]
            stats[lab]["cases"] += 1
            stats[lab]["base_hit"] += any(f in gs for f in c[p][:10])
            stats[lab]["fix_hit"] += any(f in gs for f in fp[p][:10])
    res = {"note": "cases sampled from the older rrfB runs (agreement.md); hit = a gold fact-check in the top 10 "
                   "of the frozen final base run / of the selected fix, analysis half",
           "selected": {t: {k: selected[t][k] for k in ("variant", "n", "alpha")} for t in TRACKS},
           "per_category": {k: dict(v) for k, v in sorted(stats.items())}}
    with open(os.path.join(out_dir, "diagnose.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    lines = ["# S2-6c diagnosis on the adjudicated cases (analysis half)", "", res["note"] + ".", "",
             "| category | cases | gold in top 10, base | gold in top 10, fix |", "|---|---|---|---|"]
    for k, v in res["per_category"].items():
        lines.append(f"| {k} | {v['cases']} | {v['base_hit']} | {v['fix_hit']} |")
    with open(os.path.join(out_dir, "diagnose.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("estimate", "tune", "heldout", "diagnose"))
    ap.add_argument("--config", default="configs/error_fix/s2-6c_topic_rerank.yaml")
    ap.add_argument("--bench", type=int, default=0, help="estimate: score this many random pairs for throughput")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    {"estimate": lambda: cmd_estimate(cfg, args.bench), "tune": lambda: cmd_tune(cfg),
     "heldout": lambda: cmd_heldout(cfg), "diagnose": lambda: cmd_diagnose(cfg)}[args.command]()


if __name__ == "__main__":
    main()
