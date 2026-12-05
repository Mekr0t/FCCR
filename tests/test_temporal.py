"""Unit tests for src/temporal.py (toy data only; no dataset needed)."""

import math

import numpy as np
import pytest

from src.retrieval.fusion import rrf_fuse
from src.temporal import (
    DAY, TS_MAX, TS_MIN, Decay, LLRPrior, delta_days, dt_array, earliest_timestamp, histogram,
    check_baseline_consistency, check_baseline_exact, instance_timestamps, rank_scores, rescore, rrf_scores, signed_log,
)

T0 = 1_600_000_000.0


def test_delta_days_sign_positive_when_fact_check_first():
    assert delta_days(T0 + 3 * DAY, T0) == pytest.approx(3.0)  # fact-check 3 days before the post
    assert delta_days(T0, T0 + 5 * DAY) == pytest.approx(-5.0)  # fact-check after the post
    assert delta_days(T0, T0) == 0.0


def test_delta_days_missing_is_none():
    assert delta_days(None, T0) is None
    assert delta_days(T0, None) is None


def test_earliest_timestamp_min_and_max_over_instances():
    inst = [(T0 + 10 * DAY, "a"), (T0, "b"), (None, "c"), (T0 + 40 * DAY, "d")]
    assert earliest_timestamp(inst) == T0
    assert earliest_timestamp(inst, "max") == T0 + 40 * DAY
    with pytest.raises(ValueError):
        earliest_timestamp(inst, "median")


@pytest.mark.parametrize("bad", ["", None, [], [(None, "x")], [(float("nan"), "x")], [(TS_MAX + 1, "x")], [(TS_MIN - 1, "x")], [()], "junk"])
def test_missing_or_invalid_instances_give_no_timestamp(bad):
    assert instance_timestamps(bad) == []
    assert earliest_timestamp(bad) is None


def test_out_of_range_instance_is_ignored_when_a_valid_one_exists():
    assert earliest_timestamp([(4_364_582_280.0, "x"), (T0, "y")]) == T0


def test_iso_timestamps_use_explicit_offsets_and_the_same_date_window():
    instances = [
        ("2020-09-13 14:26:40+02", "x"),
        ("2020-09-13T07:26:40-05:00", "x"),
        (T0, "x"),
        ("2020-09-13 12:26:40", "x"),
        ("9999-99-99 99:99:99+99", "x"),
        ("2108-01-01 00:00:00+00", "x"),
    ]
    assert instance_timestamps(instances) == [T0, T0, T0]


def test_signed_log_symmetric_and_zero():
    x = signed_log(np.array([-9.0, 0.0, 9.0, np.nan]))
    assert x[0] == pytest.approx(-math.log(10)) and x[1] == 0.0 and x[2] == pytest.approx(math.log(10))
    assert np.isnan(x[3])


def test_histogram_clips_out_of_range_to_end_bins_and_skips_nan():
    edges = np.array([-2.0, 0.0, 2.0])
    h = histogram(np.array([-5.0, -1.0, 1.0, 1.5, 99.0, np.nan]), edges)
    assert h.tolist() == [2.0, 3.0]


def test_llr_fit_smoothing_and_sign():
    edges = np.array([-2.0, 0.0, 2.0])
    # gold: all in the positive bin; negatives: all in the negative bin (x = ln(1+dt))
    gold = [e - 1 for e in [math.e] * 10]  # dt = e - 1 days -> x = 1
    neg = [-(math.e - 1)] * 10  # x = -1
    p = LLRPrior.fit(gold, neg, edges=edges, alpha=1.0, clip=10.0)
    # pg = [1/12, 11/12], pn = [11/12, 1/12]
    assert p.llr[1] == pytest.approx(math.log(11))
    assert p.llr[0] == pytest.approx(-math.log(11))
    assert p.meta["n_gold"] == 10 and p.meta["n_neg"] == 10


def test_llr_clipping():
    edges = np.array([-2.0, 0.0, 2.0])
    p = LLRPrior.fit([math.e - 1] * 1000, [-(math.e - 1)] * 1000, edges=edges, alpha=0.01, clip=2.0)
    assert p.llr.max() == 2.0 and p.llr.min() == -2.0


def test_llr_apply_out_of_range_missing_and_roundtrip():
    edges = np.array([-2.0, 0.0, 2.0])
    p = LLRPrior(edges, [-0.5, 0.7])
    dt = np.array([1000.0, -1000.0, 0.0, np.nan])  # +big -> end bin 1, -big -> end bin 0, 0 -> bin 1, missing -> 0
    assert p(dt).tolist() == [0.7, -0.5, 0.7, 0.0]
    assert p([None, 1.0]).tolist() == [0.0, 0.7]
    q = LLRPrior.from_dict(p.to_dict())
    assert q.edges.tolist() == edges.tolist() and q.llr.tolist() == [-0.5, 0.7]


def test_decay_values_cap_and_missing():
    f = Decay(30.0, max_units=10.0)
    out = f(np.array([0.0, 30.0, -60.0, 1e6, np.nan]))
    assert out.tolist() == [0.0, -1.0, -2.0, -10.0, -1.0]
    with pytest.raises(ValueError):
        Decay(0)


def test_dt_array_missing_times():
    out = dt_array(T0 + DAY, [T0, None])
    assert out[0] == pytest.approx(1.0) and np.isnan(out[1])
    assert np.isnan(dt_array(None, [T0])).all()


def test_rrf_scores_match_fusion_order():
    r1 = {"1": [10, 11, 12, 13], "2": [20, 21, 22, 23]}
    r2 = {"1": [12, 10, 14, 11], "2": [23, 22, 21, 20]}
    sc = rrf_scores([r1, r2], [1.0, 0.5], k=10)
    fused = rrf_fuse([r1, r2], [1.0, 0.5], k=10, top_n=100)
    for p, order in fused.items():
        by_score = sorted(sc[p], key=lambda f: -sc[p][f])
        assert [sc[p][f] for f in order] == [sc[p][f] for f in by_score]  # same score sequence
    assert sc["1"][10] == pytest.approx(1 / 11 + 0.5 / 12)


def test_rank_scores():
    assert rank_scores({"1": [5, 6]})["1"] == {5: 1 / 61, 6: 1 / 62}


def _setup():
    preds = {"1": [100, 101, 102, 103]}
    post_time = {1: T0}
    # fc 101 is 1 day before the post, 100 is 400 days after, 102 has no timestamp, 103 is 2000 days before
    fc_time = {100: T0 + 400 * DAY, 101: T0 - DAY, 102: None, 103: T0 - 2000 * DAY}
    return preds, post_time, fc_time


def test_rescore_lambda_zero_reproduces_base_exactly():
    preds, pt, ft = _setup()
    assert rescore(preds, pt, ft, Decay(30), 0.0) == {"1": [100, 101, 102, 103]}
    assert rescore(preds, pt, ft, Decay(30), 0.0, top_n=2) == {"1": [100, 101]}


def test_rescore_math_with_decay():
    preds, pt, ft = _setup()
    base = {"1": {100: 1.0, 101: 0.9, 102: 0.8, 103: 0.7}}
    lam = 0.05
    out = rescore(preds, pt, ft, Decay(100.0), lam, base)
    # s = base/1.0 + lam * f; f = -|dt|/100 (capped at -10): 100 -> -4, 101 -> -0.01, 102 -> -1 (missing), 103 -> -10
    s = {100: 1.0 - 0.05 * 4, 101: 0.9 - 0.05 * 0.01, 102: 0.8 - 0.05 * 1, 103: 0.7 - 0.05 * 10}
    assert out["1"] == sorted(s, key=lambda f: -s[f])
    assert out["1"][0] == 101  # the temporally close candidate overtakes the base top-1


def test_rescore_normalises_base_by_top_score_and_default_rank_base():
    preds, pt, ft = _setup()
    big = {"1": {100: 10.0, 101: 9.0, 102: 8.0, 103: 7.0}}
    small = {"1": {100: 0.1, 101: 0.09, 102: 0.08, 103: 0.07}}
    f = Decay(100.0)
    assert rescore(preds, pt, ft, f, 0.05, big) == rescore(preds, pt, ft, f, 0.05, small)
    assert rescore(preds, pt, ft, f, 0.05) == rescore(preds, pt, ft, f, 0.05, rank_scores(preds))


def test_rescore_ties_keep_base_order_and_missing_post_time_is_neutral():
    preds = {"1": [5, 6, 7], "2": [8, 9]}
    out = rescore(preds, {1: None, 2: T0}, {5: T0, 6: T0, 7: T0, 8: T0, 9: T0}, LLRPrior([-1, 1], [0.0]), 1.0,
                  {"1": {5: 1, 6: 1, 7: 1}, "2": {8: 1, 9: 1}})
    assert out == {"1": [5, 6, 7], "2": [8, 9]}


def test_rescore_rejects_negative_lambda():
    preds, pt, ft = _setup()
    with pytest.raises(ValueError):
        rescore(preds, pt, ft, Decay(30), -0.1)


def test_rescore_cuts_to_top_n_before_applying_temporal_score():
    # 101-entry baseline: rank 101 has by far the best temporal value but must never enter the top 100
    fcs = list(range(1, 102))
    preds = {"1": fcs}
    post_time = {1: T0}
    fc_time = {f: T0 for f in fcs}
    fc_time[101] = T0 - 3 * DAY  # fact-check 3 days before the post
    feat = lambda dt: np.where(np.isfinite(dt), (np.abs(dt) > 1).astype(float) * 10.0, 0.0)
    for lam in (0.0, 0.5):
        out = rescore(preds, post_time, fc_time, feat, lam, None, top_n=100)["1"]
        assert len(out) == 100
        assert 101 not in out
    # and the candidate set is exactly the original top 100
    assert set(out) == set(range(1, 101))


def _fusion_fixture():
    r1 = {"1": [10, 11, 12, 13], "2": [20, 21, 22, 23]}
    r2 = {"1": [11, 10, 14, 12], "2": [21, 22, 20, 24]}
    saved = rrf_fuse([r1, r2], [1.0, 0.5], k=60, top_n=3)
    return r1, r2, saved


def test_baseline_consistency_accepts_matching_inputs():
    r1, r2, saved = _fusion_fixture()
    check_baseline_consistency(saved, rrf_scores([r1, r2], [1.0, 0.5], 60), name="fx")


def test_baseline_consistency_rejects_changed_inputs():
    r1, r2, saved = _fusion_fixture()
    # regenerated input: post 1 now ranks 14 first in run 2 -> saved ranking no longer reproduced
    r2b = {"1": [14, 13, 12, 11], "2": r2["2"]}
    with pytest.raises(ValueError, match="fx"):
        check_baseline_consistency(saved, rrf_scores([r1, r2b], [1.0, 0.5], 60), name="fx")
    # a saved candidate that vanished from the inputs
    r1c = {"1": [10, 11, 12, 13], "2": [20, 21, 99, 23]}
    r2c = {"1": r2["1"], "2": [21, 20, 23, 24]}
    with pytest.raises(ValueError, match="fx"):
        check_baseline_consistency(saved, rrf_scores([r1c, r2c], [1.0, 0.5], 60), name="fx")
    # different post set
    with pytest.raises(ValueError, match="fx"):
        check_baseline_consistency(saved, rrf_scores([{"1": r1["1"]}], [1.0], 60), name="fx")


def test_baseline_exact_accepts_and_rejects_tie_order_change():
    # 10 and 11 tie exactly (rank 1 vs rank 2 in two equally weighted runs); fusion breaks the tie by fc_id
    r1 = {"1": [10, 11, 12], "2": [20, 21, 22]}
    r2 = {"1": [11, 10, 12], "2": [21, 20, 22]}
    saved = rrf_fuse([r1, r2], [1.0, 1.0], k=60, top_n=3)
    assert saved["1"][:2] == [10, 11]
    check_baseline_exact(saved, [r1, r2], [1.0, 1.0], 60, name="fx")
    # swapping the two runs' roles keeps every score identical, so the score-only check cannot see
    # a tie-order change; fabricate one by saving the tie in the other order
    swapped = {"1": [11, 10, 12], "2": saved["2"]}
    check_baseline_consistency(swapped, rrf_scores([r1, r2], [1.0, 1.0], 60), name="fx")  # passes: scores tie
    with pytest.raises(ValueError, match=r"fx.*post 1"):
        check_baseline_exact(swapped, [r1, r2], [1.0, 1.0], 60, name="fx")


def _runner(monkeypatch, tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_temporal

    monkeypatch.setattr(run_temporal, "resolve", lambda rel: str(tmp_path / rel))
    run_temporal._CACHE.clear()
    return run_temporal


def _put(tmp_path, name, preds, rec=None):
    import json

    d = tmp_path / "results" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "predictions.json").write_text(json.dumps(preds))
    (d / "metrics.json").write_text(json.dumps(rec or {"config": {}}))


def _fused_base(tmp_path, ra, rb, weights=(1.0, 1.0), k=60):
    """Write input runs in1/in2, fuse them and save the base run the way run_fusion does (predictions + scores.json)."""
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_fusion

    saved = rrf_fuse([ra, rb], list(weights), k=k, top_n=3)
    _put(tmp_path, "in1", ra)
    _put(tmp_path, "in2", rb)
    cfg = {"inputs": [{"run": "in1", "weight": weights[0]}, {"run": "in2", "weight": weights[1]}], "rrf_k": k}
    _put(tmp_path, "fx_base", saved, {"config": cfg})
    run_fusion.save_fused_scores(str(tmp_path / "results" / "fx_base" / "scores.json"), saved, [ra, rb], list(weights), k)
    return saved, json


def test_load_base_uses_saved_scores_not_regenerated_inputs(tmp_path, monkeypatch):
    # Reviewer's case (PR #25): two equally weighted inputs A=[10,20,30], B=[10,30,20] fuse to the order
    # [10,20,30] (20 and 30 tie exactly and the id breaks the tie). If B is regenerated as [10,20,30] the
    # fused ORDER is still [10,20,30], so order-only checks accept it, but 20 now scores higher than 30
    # and the normalised base term changes; with a small temporal bonus for 20 the reranked output flips from [10, 20, 30] to [20, 10, 30].
    # load_base must therefore return the scores saved with the run, not recompute them from the inputs.
    ra = {"1": [10, 20, 30], "2": [10, 20, 30]}
    rb = {"1": [10, 30, 20], "2": [10, 30, 20]}
    saved, json = _fused_base(tmp_path, ra, rb)
    assert saved["1"] == [10, 20, 30]
    rt = _runner(monkeypatch, tmp_path)
    preds, scores0, _ = rt.load_base("fx_base")
    day = 86400.0
    post_time = {1: 0.0, 2: 0.0}
    fc_time = {10: 0.0, 20: -0.2 * day, 30: 0.0}  # dt = 0.2 days for fc 20, 0 for the others
    feat = lambda dt: np.where(np.isnan(dt), 0.0, dt)  # noqa: E731
    before = rescore(preds, post_time, fc_time, feat, 0.1, scores0, top_n=3)["1"]
    assert before == [10, 20, 30]

    rb2 = {"1": [10, 20, 30], "2": [10, 20, 30]}  # regenerated input; fused order is unchanged
    assert rrf_fuse([ra, rb2], [1.0, 1.0], k=60, top_n=3) == saved
    (tmp_path / "results" / "in2" / "predictions.json").write_text(json.dumps(rb2))
    rt._CACHE.clear()
    preds2, scores1, _ = rt.load_base("fx_base")  # no error: the saved run is self-consistent
    assert preds2 == preds and scores1 == scores0  # original saved scores, bit for bit
    assert rescore(preds2, post_time, fc_time, feat, 0.1, scores1, top_n=3)["1"] == before
    # what recomputing from the regenerated inputs would have produced: a different output
    assert rescore(preds2, post_time, fc_time, feat, 0.1, rrf_scores([ra, rb2], [1.0, 1.0], 60), top_n=3)["1"] == [20, 10, 30]
    rt._CACHE.clear()


def test_load_base_missing_scores_json_is_a_clear_error(tmp_path, monkeypatch):
    ra = {"1": [10, 11, 12], "2": [20, 21, 22]}
    rb = {"1": [12, 11, 10], "2": [22, 21, 20]}
    _fused_base(tmp_path, ra, rb, weights=(1.0, 0.5))
    (tmp_path / "results" / "fx_base" / "scores.json").unlink()
    rt = _runner(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError, match=r"fx_base.*run_fusion.py --config configs/fx_base.yaml"):
        rt.load_base("fx_base")
    rt._CACHE.clear()


def test_load_base_rejects_scores_inconsistent_with_predictions(tmp_path, monkeypatch):
    import json

    ra = {"1": [10, 11, 12], "2": [20, 21, 22]}
    rb = {"1": [12, 11, 10], "2": [22, 21, 20]}
    saved, _ = _fused_base(tmp_path, ra, rb, weights=(1.0, 0.5))
    path = tmp_path / "results" / "fx_base" / "scores.json"
    good = json.loads(path.read_text())
    rt = _runner(monkeypatch, tmp_path)
    rt.load_base("fx_base")  # consistent: loads
    rt._CACHE.clear()

    def check(bad, match):
        path.write_text(json.dumps(bad))
        rt._CACHE.clear()
        with pytest.raises(ValueError, match=match):
            rt.load_base("fx_base")
        rt._CACHE.clear()

    check({"1": good["1"]}, "fx_base")  # missing post
    miss = {"1": {f: v for f, v in good["1"].items() if f != "11"}, "2": good["2"]}
    check(miss, "fx_base.*no score")  # missing candidate
    swapped = {"1": dict(zip(good["1"], reversed(list(good["1"].values())))), "2": good["2"]}
    check(swapped, "fx_base.*order")  # saved order contradicts the scores
    extra = {**good, "3": {"1": 1.0}}
    check(extra, "fx_base")  # post set differs from predictions


def test_temporal_runner_refuses_test_split():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_temporal

    with pytest.raises(SystemExit):
        run_temporal.run_one({"eval_split": "test"})
