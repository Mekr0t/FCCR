"""Unit tests for scripts/temporal_deployment.py (synthetic data only)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import temporal_deployment  # noqa: E402
from temporal_deployment import (  # noqa: E402
    evaluate_system,
    filter_after_post,
    gold_after_share,
    gold_survivors,
    main,
    require_same_posts,
    s_at_k,
)

DAY = 86400.0
T0 = 1_600_000_000.0
POST_TIME = {1: T0, 2: T0, 3: None}
FC_TIME = {10: T0 - 5 * DAY, 11: T0 + 3 * DAY, 12: None, 13: T0, 14: T0 + 1 * DAY}


def test_filter_drops_only_strictly_after_keeps_missing_and_order():
    preds = {"1": [11, 10, 12, 13, 14], "2": [14, 13]}
    out, unknown = filter_after_post(preds, POST_TIME, FC_TIME)
    assert out["1"] == [10, 12, 13]  # 11 and 14 are after the post; dt == 0 (13) and unknown (12) are kept
    assert out["2"] == [13]
    assert unknown == {"1": 1, "2": 0}


def test_filter_keeps_everything_when_post_time_missing():
    out, unknown = filter_after_post({"3": [11, 10, 12]}, POST_TIME, FC_TIME)
    assert out["3"] == [11, 10, 12]
    assert unknown["3"] == 3


def test_gold_survivors_and_answerable_count():
    gold = {"1": {11, 14}, "2": {11, 12}, "3": {11}}
    surv = gold_survivors(gold, POST_TIME, FC_TIME)
    assert surv["1"] == set()  # all gold after the post: unanswerable
    assert surv["2"] == {12}  # unknown timestamp is kept
    assert surv["3"] == {11}  # post without a time
    assert sum(1 for v in surv.values() if v) == 2


def test_s_at_k_micro_and_empty():
    gold = {"1": {10}, "2": {99}}
    preds = {"1": [10], "2": [13]}
    assert s_at_k(preds, gold, ["1", "2"]) == 0.5
    assert s_at_k(preds, gold, []) is None


def test_gold_after_share_counts_only_dated_pairs():
    gold = {"1": {10, 11, 12}, "3": {11}}
    r = gold_after_share(gold, POST_TIME, FC_TIME)
    assert r == {"pairs_with_both_dates": 2, "gold_after_post": 1, "share": 0.5}


@pytest.mark.parametrize("args", [["--split", "test"], ["test"], ["--allow-test"]])
def test_script_refuses_test(args):
    with pytest.raises(SystemExit) as e:
        main(args)
    assert "dev split only" in str(e.value)


def test_require_same_posts_passes_when_ids_equal():
    require_same_posts({"1": [10], "2": [13]}, {"1": {10}, "2": {99}}, "run")
    require_same_posts({1: [10]}, {"1": {10}}, "run")  # int keys are compared as str


def test_require_same_posts_raises_on_missing_post():
    with pytest.raises(ValueError, match=r"run: .*1 missing \(first: \['2'\]\), 0 extra"):
        require_same_posts({"1": [10]}, {"1": {10}, "2": {99}}, "run")


def test_require_same_posts_raises_on_extra_post():
    with pytest.raises(ValueError, match=r"1 extra \(first: \['3'\]\)"):
        require_same_posts({"1": [10], "3": [13]}, {"1": {10}}, "run")


def test_evaluate_system_rejects_run_missing_a_post(monkeypatch):
    # Reviewer's case: post "2" is a miss (its gold 99 is never retrieved). Dropping it from the
    # predictions leaves the headline S@10/MRR unchanged, but S@10 on answerable posts (built from
    # the prediction ids) goes 0.5 -> 1.0. The ID check must stop this before any metric is computed.
    preds_full_missing = {"1": [10]}  # post "2" absent
    metrics = {"headline_s_at_10": 0.5, "headline_mrr_at_10": 0.5}
    files = {"predictions.json": preds_full_missing, "metrics.json": metrics}
    monkeypatch.setattr(temporal_deployment, "_read_json", lambda path: files[os.path.basename(path)])
    ctx = {
        "gold": {"1": {10}, "2": {99}},
        "post_langs": {1: "eng", 2: "eng"},
        "post_time": POST_TIME,
        "fc_time": FC_TIME,
    }
    with pytest.raises(ValueError, match=r"missing \(first: \['2'\]\)"):
        temporal_deployment.evaluate_system("sys", "run_x", "monolingual", ctx)
