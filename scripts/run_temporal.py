r"""Re-score an existing run with the temporal signal (nothing is re-retrieved).

Usage:
    .venv\Scripts\python.exe scripts\run_temporal.py --config configs\temporal_mono_dev_rrfB_llr_l0.1.yaml
    .venv\Scripts\python.exe scripts\run_temporal.py --sweep configs\sweeps\temporal_dev.yaml [--write-configs]

Config keys: run_name, data_dir, track, eval_split, k (10), top_n (100), text_variant and
model_label (results.md columns only); `base_run` (results/<base_run>/predictions.json is the
candidate list; if the base run's metrics.json is a fusion run, the fused scores saved next to it
(results/<base_run>/scores.json, written by run_fusion.py) are used and validated against the saved
ranking; they are never recomputed from the input runs, which may have been regenerated since;
otherwise 1/(60+rank) is used); `feature` (llr | decay); `lam` (>= 0; 0 reproduces
the base run); `tau` (days, decay only); `prior` (path of the fitted LLR prior json, default
results/temporal/llr_prior.json; llr only).

Re-scoring (src/temporal.py): s(d) = base(d)/base(top1 of the post) + lam * f(dt), dt = post time
minus fact-check time in days. Dividing by the post's top-1 base score puts the base term in
(0, 1] for every base run, so lam is comparable across runs.

A sweep YAML (configs/sweeps/, not matched by the config tests) has `name_prefix`, `base` (shared
config keys) and `groups` ({track, tok, short, base_run, text_variant, model_label, lams, features,
taus}); one config per grid point is written to configs/ and, unless --write-configs, run.

eval_split test is refused unless --allow-test is passed (final frozen configuration only).
Outputs: results/<run_name>/metrics.json, predictions.json (top_n, gitignored) and a results.md row.
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import yaml  # noqa: E402

from run_bm25 import resolve, update_results_table  # noqa: E402
from run_fusion import RECALL_KS, _scores  # noqa: E402
from src.checks import assert_predictions_in_pool  # noqa: E402
from src.data import eval_units, load_reference, load_split  # noqa: E402
from src.evaluate import save_predictions  # noqa: E402
from src.temporal import Decay, LLRPrior, check_baseline_consistency, rank_scores, rescore, times_from_frame  # noqa: E402

DEFAULT_PRIOR = "results/temporal/llr_prior.json"
_CACHE = {}


def _read_json(rel):
    with open(resolve(rel), encoding="utf-8") as f:
        return json.load(f)


def load_times(data_dir):
    """(post_time, fc_time) dicts for a split dir, memoised across runs of one process."""
    if data_dir not in _CACHE:
        posts, fcs, _, _ = load_split(resolve(data_dir))
        _CACHE[data_dir] = (times_from_frame(posts), times_from_frame(fcs))
    return _CACHE[data_dir]


def load_saved_scores(base_run, preds):
    """Fused scores {post: {fc_id: score}} saved with a fusion run, validated against its saved ranking."""
    rel = os.path.join("results", base_run, "scores.json")
    if not os.path.isfile(resolve(rel)):
        raise FileNotFoundError(f"base run {base_run!r} has no scores.json; re-run the fusion config: "
                                f"scripts/run_fusion.py --config configs/{base_run}.yaml")
    raw = _read_json(rel)
    scores = {str(p): {int(f): float(v) for f, v in d.items()} for p, d in raw.items()}
    name = f"base run {base_run!r}"
    for p, fcs in preds.items():
        missing = [f for f in fcs if int(f) not in scores.get(str(p), {})]
        if missing:
            raise ValueError(f"{name}: scores.json has no score for {len(missing)} saved candidate(s) of post {p}; "
                             "re-run the fusion config")
    check_baseline_consistency(preds, scores, name=name)
    return scores


def load_base(base_run):
    """(base predictions, base score dict, base record) of a finished run."""
    key = ("base", base_run)
    if key not in _CACHE:
        preds = _read_json(os.path.join("results", base_run, "predictions.json"))
        rec = _read_json(os.path.join("results", base_run, "metrics.json"))
        cfg = rec["config"]
        if "inputs" in cfg:  # fusion run: the fused scores saved by run_fusion.py
            scores = load_saved_scores(base_run, preds)
        else:
            scores = rank_scores(preds)
        _CACHE[key] = (preds, scores, rec)
    return _CACHE[key]


def make_feature(cfg):
    kind = cfg["feature"]
    if kind == "llr":
        prior = _read_json(cfg.get("prior", DEFAULT_PRIOR))
        return LLRPrior.from_dict(prior["tracks"][cfg["track"]])
    if kind == "decay":
        return Decay(cfg["tau"])
    raise ValueError(f"feature must be llr or decay, got {kind!r}")


def run_one(cfg, allow_test=False):
    split = cfg["eval_split"]
    if split == "test" and not allow_test:
        raise SystemExit("refusing to run the temporal re-scoring on the test split (final frozen config only; pass --allow-test)")
    top_n, k, track = int(cfg.get("top_n", 100)), int(cfg.get("k", 10)), cfg["track"]
    lam = float(cfg["lam"])
    base_preds, base_scores, base_rec = load_base(cfg["base_run"])
    post_time, fc_time = load_times(cfg["data_dir"])
    feature = make_feature(cfg)

    t0 = time.time()
    preds = rescore(base_preds, post_time, fc_time, feature, lam, base_scores, top_n)
    rescore_s = time.time() - t0

    split_dir = resolve(cfg["data_dir"])
    units = eval_units(split_dir, track, split)
    gold = {p: set(v) for p, v in load_reference(split_dir, track).items()}
    post_langs = {p: u["lang"] for u in units for p in u["post_ids"]}
    if {str(p) for p in base_preds} != {str(p) for p in gold}:
        raise ValueError("base run does not cover exactly the reference post set")
    assert_predictions_in_pool(preds, units)
    pool = "per-language" if track == "monolingual" else "all"

    headline, mrr, metrics = _scores(preds, gold, post_langs, track, k)
    macro = metrics.get("macro_avg_s_at_k") if track == "monolingual" else None
    recall = {f"s_at_{kk}": _scores(preds, gold, post_langs, track, kk)[0] for kk in RECALL_KS}

    run_name, label, variant = cfg["run_name"], cfg.get("model_label", "temporal"), cfg.get("text_variant", "mixed")
    out_dir = resolve(os.path.join("results", run_name))
    os.makedirs(out_dir, exist_ok=True)
    record = {
        "run_name": run_name, "model": label, "model_id": "temporal-rescore", "text_variant": variant,
        "pool": pool, "split": split, "track": track,
        "base_run": cfg["base_run"], "feature": cfg["feature"], "lam": lam, "tau": cfg.get("tau"),
        "base_headline_s_at_10": base_rec["headline_s_at_10"], "base_headline_mrr_at_10": base_rec["headline_mrr_at_10"],
        "headline_s_at_10": headline, "headline_mrr_at_10": mrr,
        "headline_note": "monolingual: mean over languages; crosslingual: micro over posts",
        "candidate_recall": recall, "metrics": metrics, "timing": {"rescore_s": rescore_s}, "config": cfg,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    save_predictions(preds, os.path.join(out_dir, "predictions.json"), k=top_n)
    update_results_table(resolve(os.path.join("results", "results.md")), run_name, variant, pool, split,
                         track, headline, mrr, macro, model=label)
    print(f"{run_name}: S@10={headline:.4f} MRR={mrr:.4f} (base {base_rec['headline_s_at_10']:.4f} / "
          f"{base_rec['headline_mrr_at_10']:.4f})")
    return record


def _fmt(x):
    return f"{float(x):g}"


def expand_sweep(sw):
    """Expand a sweep mapping into a list of run configs (one per grid point)."""
    cfgs = []
    for g in sw["groups"]:
        stem = f"{sw['name_prefix']}_{g['tok']}_dev_{g['short']}"
        common = {**sw["base"], "track": g["track"], "base_run": g["base_run"],
                  "model_label": g["model_label"]}
        for lam in g["lams"]:
            if float(lam) == 0:
                cfgs.append({"run_name": f"{stem}_l0", **common, "text_variant": f"{g['text_variant']}+none",
                             "feature": "llr", "lam": 0.0})
                continue
            if "llr" in g["features"]:
                cfgs.append({"run_name": f"{stem}_llr_l{_fmt(lam)}", **common, "text_variant": f"{g['text_variant']}+llr",
                             "feature": "llr", "lam": float(lam)})
            if "decay" in g["features"]:
                for tau in g["taus"]:
                    cfgs.append({"run_name": f"{stem}_decay_t{_fmt(tau)}_l{_fmt(lam)}", **common,
                                 "text_variant": f"{g['text_variant']}+decay{_fmt(tau)}", "feature": "decay",
                                 "lam": float(lam), "tau": float(tau)})
    return cfgs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--config")
    g.add_argument("--sweep")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--write-configs", action="store_true", help="with --sweep: only write the expanded configs")
    args = ap.parse_args()
    if args.config:
        with open(resolve(args.config), encoding="utf-8") as f:
            run_one(yaml.safe_load(f), args.allow_test)
        return
    with open(resolve(args.sweep), encoding="utf-8") as f:
        cfgs = expand_sweep(yaml.safe_load(f))
    for cfg in cfgs:
        with open(resolve(os.path.join("configs", cfg["run_name"] + ".yaml")), "w", encoding="utf-8", newline="\n") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"wrote {len(cfgs)} configs to configs/")
    if not args.write_configs:
        for cfg in cfgs:
            run_one(cfg, args.allow_test)


if __name__ == "__main__":
    main()
