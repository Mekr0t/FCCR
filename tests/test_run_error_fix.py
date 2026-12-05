"""Unit tests for scripts/run_error_fix.py (S2-6c): tiny fakes, no model, no data."""

import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_error_fix as ef  # noqa: E402

VARIANTS = ["eng", "orig", "both"]


def row(variant="eng", n=50, alpha=0.3, s=0.5, mrr=0.3):
    return {"variant": variant, "n": n, "alpha": alpha, "s_at_10": s, "mrr_at_10": mrr}


def test_load_halves_and_overlap(tmp_path):
    p = tmp_path / "split.json"
    p.write_text(json.dumps({"analysis": [1, 2], "heldout": [3]}))
    a, h = ef.load_halves(str(p))
    assert a == {"1", "2"} and h == {"3"}
    p.write_text(json.dumps({"analysis": [1, 2], "heldout": [2]}))
    with pytest.raises(ValueError):
        ef.load_halves(str(p))


def test_restrict_keeps_only_half():
    cands = {"1": [5, 6], "2": [7], "3": [8]}
    gold = {"1": {5}, "2": {7}, "3": {9}}
    langs = {"1": "eng", "2": "fra", "3": "eng"}
    c, g, l = ef.restrict(cands, gold, langs, {"1", "3"})
    assert set(c) == set(g) == set(l) == {"1", "3"}


def test_grid_size():
    g = {"text_variants": VARIANTS, "ns": [20, 50], "alphas": [0.1, 0.2, 0.3, 0.5]}
    assert len(ef.grid_configs(g)) == 24


def test_selection_best_s_then_mrr():
    rows = [row(s=0.5, mrr=0.3), row("orig", s=0.6, mrr=0.2), row("both", s=0.6, mrr=0.25)]
    assert ef.select_best(rows, VARIANTS)["variant"] == "both"


def test_selection_tiebreaks_n_then_alpha_then_variant():
    rows = [row(n=50, alpha=0.1), row(n=20, alpha=0.5), row(n=20, alpha=0.2)]
    b = ef.select_best(rows, VARIANTS)
    assert (b["n"], b["alpha"]) == (20, 0.2)
    rows = [row("both", n=20, alpha=0.2), row("orig", n=20, alpha=0.2)]
    assert ef.select_best(rows, VARIANTS)["variant"] == "orig"


def test_selection_ignores_float_noise():
    rows = [row(n=50, s=0.5 + 1e-15), row(n=20, s=0.5)]
    assert ef.select_best(rows, VARIANTS)["n"] == 20


def test_selected_even_if_worse_than_base_is_still_selected():
    # the rule never compares with the base
    assert ef.select_best([row(s=0.1, mrr=0.0)], VARIANTS)["s_at_10"] == 0.1


def test_paired_changes():
    gold = {"1": {10}, "2": {20}, "3": {30}}
    base = {"1": [10] + list(range(100, 109)), "2": list(range(100, 110)) + [20], "3": [30]}
    fix = {"1": list(range(100, 110)) + [10], "2": [20] + list(range(100, 109)), "3": [30]}
    p = ef.paired_changes(base, fix, gold)
    assert (p["newly_in_top10"], p["dropped_out_of_top10"], p["net"]) == (1, 1, 0)
    assert p["newly_in_ids"] == ["2"] and p["dropped_ids"] == ["1"]


def test_heldout_guard_missing_selected(tmp_path):
    with pytest.raises(SystemExit, match="selected.json is missing"):
        ef.check_heldout_allowed(str(tmp_path))


def test_heldout_guard_existing_heldout(tmp_path):
    (tmp_path / "selected.json").write_text("{}")
    ef.check_heldout_allowed(str(tmp_path))  # allowed
    (tmp_path / "heldout.json").write_text("{}")
    with pytest.raises(SystemExit, match="exactly once"):
        ef.check_heldout_allowed(str(tmp_path))


def test_noscorer_refuses():
    with pytest.raises(RuntimeError):
        ef.NoScorer().score([("a", "b")])


def test_fix_preds_reorders_head():
    cands = {"1": [1, 2, 3, 4]}
    scores = {("1", "1"): 0.0, ("1", "2"): 0.0, ("1", "3"): 10.0}
    out = ef.fix_preds(cands, scores, 3, 1.0)
    assert out["1"] == [3, 1, 2, 4]
