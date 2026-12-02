"""Unit tests for scripts/temporal_deployment.py (synthetic data only)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from temporal_deployment import filter_after_post, gold_after_share, gold_survivors, main, s_at_k  # noqa: E402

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
