r"""Build the dev ablation tables of S2-5 from results/temporal_*/metrics.json (aggregates only).

Usage: .venv\Scripts\python.exe scripts\make_temporal_tables.py   -> results/temporal/dev_tables.md
Also writes a coarse text histogram of the gold / random / hard-negative delta-t distributions
(from results/temporal/delta_hist.json) so the analysis needs no plotting library.
"""

import glob
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results", "temporal")
TRACKS = (("monolingual", "mono"), ("crosslingual", "cross"))


def load_runs():
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "temporal_*", "metrics.json"))):
        with open(p, encoding="utf-8") as f:
            rows.append(json.load(f))
    return rows


def best(rows):
    return sorted(rows, key=lambda r: (-r["headline_s_at_10"], -r["headline_mrr_at_10"], r["run_name"]))[0]


def grid(rows, track, base_key):
    sel = [r for r in rows if r["track"] == track and base_key in r["run_name"]]
    lams = sorted({r["lam"] for r in sel})
    lines = ["| feature | " + " | ".join(f"lam={l:g}" for l in lams) + " |", "|---|" + "---|" * len(lams)]
    base0 = next(r for r in sel if r["lam"] == 0)
    lines.append("| none (base) | " + " | ".join(f"{base0['headline_s_at_10']:.4f}" for _ in lams) + " |")
    feats = [("llr", None)] + [("decay", t) for t in (7, 30, 90, 365)]
    for feat, tau in feats:
        cells = []
        for l in lams:
            r = [x for x in sel if x["feature"] == feat and x["lam"] == l and (tau is None or x["tau"] == tau) and (l > 0)]
            cells.append("-" if not r else f"{r[0]['headline_s_at_10']:.4f}")
        lines.append(f"| {'LLR prior' if feat == 'llr' else f'decay tau={tau}d'} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    rows = load_runs()
    md = []
    for track, tok in TRACKS:
        sel = [r for r in rows if r["track"] == track and "rrfB" in r["run_name"]]
        base = next(r for r in sel if r["lam"] == 0)
        md.append(f"#### {track}: S@10 on dev over the grid (base {base['base_run']}, fused top-100 re-scored)\n\n" + grid(rows, track, "rrfB") + "\n")
    # best per track and feature
    md.append("#### Best configuration per track and feature (chosen on dev S@10, tie-break MRR)\n")
    md.append("| track | base | feature | lam | tau | S@10 | MRR@10 | S@20 | S@50 | S@100 | delta S@10 | delta MRR | delta S@20 | delta S@50 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for track, tok in TRACKS:
        base_rows = {r["base_run"]: r for r in rows if r["track"] == track and r["lam"] == 0}
        for base_run, b in base_rows.items():
            short = "RRF B" if "rrf_" in base_run else "dense"
            md.append(f"| {tok} | {short} ({base_run}) | none | 0 | - | {b['headline_s_at_10']:.4f} | {b['headline_mrr_at_10']:.4f} | "
                      + " | ".join(f"{b['candidate_recall'][k]:.4f}" for k in ("s_at_20", "s_at_50", "s_at_100")) + " | - | - | - | - |")
            for feat in ("llr", "decay"):
                cand = [r for r in rows if r["track"] == track and r["base_run"] == base_run and r["feature"] == feat and r["lam"] > 0]
                if not cand:
                    continue
                r = best(cand)
                rc = r["candidate_recall"]
                md.append(f"| {tok} | {short} | {feat} | {r['lam']:g} | {r['tau'] if r['tau'] else '-'} | {r['headline_s_at_10']:.4f} | {r['headline_mrr_at_10']:.4f} | "
                          f"{rc['s_at_20']:.4f} | {rc['s_at_50']:.4f} | {rc['s_at_100']:.4f} | {r['headline_s_at_10'] - b['headline_s_at_10']:+.4f} | "
                          f"{r['headline_mrr_at_10'] - b['headline_mrr_at_10']:+.4f} | {rc['s_at_20'] - b['candidate_recall']['s_at_20']:+.4f} | "
                          f"{rc['s_at_50'] - b['candidate_recall']['s_at_50']:+.4f} |")
    # per-language for the best mono LLR config
    mono = [r for r in rows if r["track"] == "monolingual" and "rrfB" in r["run_name"] and r["feature"] == "llr" and r["lam"] > 0]
    bm = best(mono)
    b0 = next(r for r in rows if r["track"] == "monolingual" and r["run_name"] == "temporal_mono_dev_rrfB_l0")
    md.append(f"\n#### Per-language S@10, best monolingual config ({bm['run_name']}) vs base ({bm['base_run']})\n")
    md.append("| lang | n posts | base | + temporal (LLR) | delta |\n|---|---|---|---|---|")
    for lang, v in bm["metrics"]["per_language"].items():
        w = b0["metrics"]["per_language"][lang]
        md.append(f"| {lang} | {v['n']} | {w['s_at_k']:.4f} | {v['s_at_k']:.4f} | {v['s_at_k'] - w['s_at_k']:+.4f} |")
    md.append("")

    # coarse histogram
    with open(os.path.join(OUT, "delta_hist.json"), encoding="utf-8") as f:
        h = json.load(f)
    edges = h["edges"]
    # collapse to coarse buckets by |dt| ranges (days) using bin edges x = sign*ln(1+|dt|)
    import math
    cuts = [0, 1, 7, 30, 90, 365, 1e9]
    labs = ["0-1d", "1-7d", "7-30d", "30-90d", "90-365d", ">365d"]
    def bucket(lo_x, hi_x, side):
        return None
    md.append("#### Coarse histogram of delta t (share of pairs with a timestamp on both sides; dt = post time - fact-check time)\n")
    md.append("Built from the 0.5-wide signed-log bins of `delta_hist.json`; a bin is assigned by its centre. 'FC after post' = dt < 0.\n")
    for track, tok in TRACKS:
        md.append(f"**{track}**\n\n| side / |dt| | gold | random | hard neg top-10 | hard neg top-50 |\n|---|---|---|---|---|")
        groups = h["tracks"][track]
        def share(g, side, lo, hi):
            c = groups[g]["counts"]; tot = sum(c); s = 0
            for i in range(len(c)):
                mid = (edges[i] + edges[i + 1]) / 2
                if (mid >= 0) != (side == "pos") and not (mid == 0):
                    continue
                d = math.expm1(abs(mid))
                if lo <= d < hi:
                    s += c[i]
            return s / tot
        for side, name in (("neg", "FC after post"), ("pos", "FC before post")):
            for lo, hi, lab in zip(cuts[:-1], cuts[1:], labs):
                cells = [share(g, side, lo, hi) for g in ("gold", "random", "hardneg_top10", "hardneg_top50")]
                md.append(f"| {name}, {lab} | " + " | ".join(f"{c:.1%} {'#' * round(c * 40)}" if i == 0 else f"{c:.1%}" for i, c in enumerate(cells)) + " |")
        md.append("")
    with open(os.path.join(OUT, "dev_tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
