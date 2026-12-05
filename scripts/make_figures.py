"""Build the stage-2 report figures from committed aggregate JSONs (issue #28).

Usage:
    python scripts/make_figures.py [--config configs/figures/figures.yaml] [--root DIR] [--out DIR]
                                   [--only temporal|ablation|per_language|recall ...]

Inputs (listed in the config): results/<run>/metrics.json and results/temporal/delta_hist.json, resolved
against --root (default: the repository root). Only aggregates are read; no predictions, data/ or cache/.
Runs must be dev runs (split == "dev"). If any listed input is missing the script prints all missing files and
exits with status 2 (nothing is skipped silently). Output is deterministic (no timestamps in PDF/PNG).
"""

import argparse
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CONFIG = os.path.join(REPO, "configs", "figures", "figures.yaml")
FIGURES = ("temporal", "ablation", "per_language", "recall")
TRACK_TITLE = {"monolingual": "Monolingual (macro over languages)", "crosslingual": "Crosslingual (micro over posts)"}
RECALL_POINTS = (10, 20, 50, 100)

# dataviz reference palette (light): categorical slots 1 and 2, plus neutrals.
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "pdf.fonttype": 42, "svg.hashsalt": "make_figures", "hatch.linewidth": 0.8,
})


class InputError(Exception):
    pass


# ---------------------------------------------------------------------------------------------- config / IO

def load_config(path):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise InputError(f"{path}: config must be a mapping")
    return cfg


def _metrics_path(root, run):
    return os.path.join(root, "results", run, "metrics.json")


def _entries(cfg, fig):
    """(section name, run name) of every metrics.json a figure needs."""
    out = []
    if fig == "ablation":
        for track, steps in (cfg.get("ablation") or {}).items():
            out += [(f"ablation/{track}", s["run"]) for s in steps]
    elif fig == "per_language":
        for track, pair in (cfg.get("per_language") or {}).items():
            out += [(f"per_language/{track}", pair["baseline"]["run"]), (f"per_language/{track}", pair["final"]["run"])]
    elif fig == "recall":
        for track, runs in (cfg.get("recall") or {}).items():
            out += [(f"recall/{track}", r["run"]) for r in runs]
    return out


def required_files(cfg, root, figures):
    files = []
    if "temporal" in figures and cfg.get("temporal"):
        files.append(os.path.join(root, cfg["temporal"]["delta_hist"]))
    for fig in figures:
        files += [_metrics_path(root, run) for _, run in _entries(cfg, fig)]
    return sorted(set(files))


def check_inputs(cfg, root, figures):
    missing = [p for p in required_files(cfg, root, figures) if not os.path.isfile(p)]
    if missing:
        raise InputError("missing input files (listed in the figures config):\n  " + "\n  ".join(missing))


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_run(root, run):
    d = read_json(_metrics_path(root, run))
    if d.get("split") != "dev":
        raise InputError(f"{run}: split is {d.get('split')!r}; figures use dev runs only")
    return d


# ---------------------------------------------------------------------------------------------- helpers

def _save(fig, out_dir, name, formats):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for fmt in formats:
        p = os.path.join(out_dir, f"{name}.{fmt}")
        meta = {"CreationDate": None, "Creator": "make_figures.py"} if fmt == "pdf" else {"Software": None}
        fig.savefig(p, format=fmt, dpi=200, metadata=meta, facecolor="white")
        paths.append(p)
    plt.close(fig)
    return paths


def _style_axis(ax, grid_axis):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------------------------- figures

def fig_temporal(cfg, root, out_dir, formats):
    t = cfg["temporal"]
    d = read_json(os.path.join(root, t["delta_hist"]))
    edges = d["edges"]
    colors = [BLUE, GREY, ORANGE, "#6a4ce2"]
    tracks = [tr for tr in TRACK_TITLE if tr in d["tracks"]]
    fig, axes = plt.subplots(1, len(tracks), figsize=(7.2, 2.9), sharey=True, squeeze=False)
    ticks_days = [-1000, -100, -10, -1, 0, 1, 10, 100, 1000]
    ticks = [math.copysign(math.log1p(abs(v)), v) for v in ticks_days]
    for ax, track in zip(axes[0], tracks):
        for color, g in zip(colors, t["groups"]):
            dens = d["tracks"][track][g["key"]]["density"]
            ax.stairs(dens, edges, color=color, linewidth=1.4, label=g["label"])
        ax.axvline(0, color=INK2, linewidth=0.7, linestyle=":")
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{v:+d}" if v else "0" for v in ticks_days], fontsize=7)
        ax.set_xlim(edges[0], edges[-1])  # full bin range: nothing cropped
        ax.set_title(TRACK_TITLE[track].split(" (")[0])
        ax.set_xlabel("dt = post - fact-check time (days; signed log axis)", fontsize=8)
        _style_axis(ax, "y")
    axes[0][0].set_ylabel("share of pairs per bin")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _save(fig, out_dir, "temporal_dt_hist", formats)


def fig_ablation(cfg, root, out_dir, formats):
    tracks = list(cfg["ablation"])
    heights = [len(cfg["ablation"][t]) + 1.2 + 0.7 * sum(bool(s.get("branch")) for s in cfg["ablation"][t]) for t in tracks]
    fig, axes = plt.subplots(len(tracks), 1, figsize=(7.2, 0.42 * sum(heights) + 0.9),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    for ax, track in zip(axes[:, 0], tracks):
        steps = cfg["ablation"][track]
        vals = [read_run(root, s["run"])["headline_s_at_10"] for s in steps]
        # top-to-bottom positions; a side-branch step gets an empty half-row above and below and dashed rules in it
        ypos, y, seps = [], 0.0, []
        for i, s in enumerate(steps):
            if s.get("branch"):
                y -= 0.35
                seps.append(y + 0.5)
            ypos.append(y)
            if s.get("branch"):
                seps.append(y - 0.5 - 0.0)
                y -= 0.35
            y -= 1.0
        for sy in seps:
            ax.axhline(sy, color=INK2, linewidth=0.7, linestyle=(0, (4, 3)))
        ax.set_ylim(min(ypos) - 0.7, 0.7)
        for y, s, v in zip(ypos, steps, vals):
            branch = bool(s.get("branch"))
            ax.barh(y, v, height=0.62, color="#b9d3f2" if branch else BLUE, edgecolor=BLUE if branch else BLUE,
                    hatch="////" if branch else None, linewidth=0.8)
            ax.text(v + 0.008, y, f"{v:.3f}", va="center", ha="left", fontsize=8, color=INK)
        ax.set_yticks(ypos)
        ax.set_yticklabels([s["label"] for s in steps], fontsize=8, color=INK)
        ax.set_xlim(0, 1.0)
        ax.set_title(f"{TRACK_TITLE[track]}, dev S@10")
        ax.tick_params(axis="y", length=0)
        _style_axis(ax, "x")
    axes[-1, 0].set_xlabel("Success@10 on dev")
    fig.tight_layout()
    return _save(fig, out_dir, "ablation_dev_s_at_10", formats)


def fig_per_language(cfg, root, out_dir, formats):
    paths = []
    for track, pair in cfg["per_language"].items():
        base, final = read_run(root, pair["baseline"]["run"]), read_run(root, pair["final"]["run"])
        bl, fl = base["metrics"]["per_language"], final["metrics"]["per_language"]
        if set(bl) != set(fl):
            raise InputError(f"per_language/{track}: language sets differ ({sorted(bl)} vs {sorted(fl)})")
        langs = sorted(bl)
        b = [bl[l]["s_at_k"] for l in langs] + [base["headline_s_at_10"]]
        f = [fl[l]["s_at_k"] for l in langs] + [final["headline_s_at_10"]]
        names = langs + ["macro avg\n(headline)"]
        x = list(range(len(names)))
        w = 0.38
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        ax.bar([i - w / 2 for i in x], b, w - 0.04, color=BLUE, label=pair["baseline"]["label"])
        ax.bar([i + w / 2 for i in x], f, w - 0.04, color=ORANGE, label=pair["final"]["label"])
        for i, (vb, vf) in enumerate(zip(b, f)):
            ax.text(i - w / 2, vb + 0.01, f"{vb:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
            ax.text(i + w / 2, vf + 0.01, f"{vf:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.axvline(len(langs) - 0.5, color=INK2, linewidth=0.7, linestyle=(0, (4, 3)))
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Success@10 on dev")
        ax.set_title(f"{TRACK_TITLE[track].split(' (')[0]}: dev S@10 per language; last group = headline macro average over languages")
        ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.1), fontsize=8)
        _style_axis(ax, "y")
        fig.tight_layout()
        paths += _save(fig, out_dir, f"per_language_{track}", formats)
    return paths


def fig_recall(cfg, root, out_dir, formats):
    tracks = list(cfg["recall"])
    fig, axes = plt.subplots(1, len(tracks), figsize=(7.2, 3.0), sharey=True, squeeze=False)
    colors = [BLUE, ORANGE, "#00b894", "#6a4ce2"]
    for ax, track in zip(axes[0], tracks):
        for c, r in zip(colors, cfg["recall"][track]):
            d = read_run(root, r["run"])
            if "candidate_recall" not in d:
                raise InputError(f"{r['run']}: no candidate_recall in metrics.json")
            ys = [d["headline_s_at_10"]] + [d["candidate_recall"][f"s_at_{k}"] for k in RECALL_POINTS[1:]]
            ax.plot(RECALL_POINTS, ys, color=c, marker="o", markersize=5, linewidth=1.6, label=r["label"])
            ax.text(RECALL_POINTS[-1] * 1.1, ys[-1], f"{ys[-1]:.3f}", va="center", fontsize=7.5, color=INK)
        ax.set_xscale("log")
        ax.set_xticks(RECALL_POINTS)
        ax.set_xticklabels([str(k) for k in RECALL_POINTS])
        ax.minorticks_off()
        ax.set_xlim(8, 190)
        ax.set_ylim(0.5, 1.0)
        ax.set_xlabel("K (candidates kept)")
        ax.set_title(TRACK_TITLE[track].split(" (")[0])
        _style_axis(ax, "y")
    axes[0][0].set_ylabel("S@K on dev")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _save(fig, out_dir, "candidate_recall_s_at_k", formats)


BUILDERS = {"temporal": fig_temporal, "ablation": fig_ablation, "per_language": fig_per_language, "recall": fig_recall}


def build(cfg, root, out_dir=None, only=None):
    """Build the selected figures (default: all that the config lists). Returns the written file paths."""
    figures = [f for f in FIGURES if cfg.get(f) and (not only or f in only)]
    if not figures:
        raise InputError("nothing to build: the config lists none of the requested figures")
    check_inputs(cfg, root, figures)
    out_dir = out_dir or os.path.join(root, cfg.get("output_dir", "report/stage2/figures"))
    formats = cfg.get("formats", ["pdf"])
    paths = []
    for f in figures:
        paths += BUILDERS[f](cfg, root, out_dir, formats)
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--root", default=REPO, help="directory holding results/ (default: repository root)")
    ap.add_argument("--out", default=None, help="output directory (default: <root>/<output_dir from config>)")
    ap.add_argument("--only", nargs="+", choices=FIGURES, help="build only these figures")
    args = ap.parse_args(argv)
    try:
        paths = build(load_config(args.config), os.path.abspath(args.root), args.out, args.only)
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
