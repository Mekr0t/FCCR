"""Unit tests for weighted RRF (src/retrieval/fusion.py) on hand-computed toy examples, plus a
sample-data smoke test of scripts/run_fusion.py (skipped when the sample predictions are absent)."""

import json
import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src.retrieval.fusion import rrf_fuse  # noqa: E402


def test_rank_math_two_lists():
    a = {"1": [10, 20, 30]}
    b = {"1": [20, 10, 40]}
    # k=1: 10 -> 1/2 + 1/3 = 5/6; 20 -> 1/3 + 1/2 = 5/6 (tie); 30 -> 1/4; 40 -> 1/4 (tie)
    # ties: equal score and equal best rank -> smaller id first
    out = rrf_fuse([a, b], k=1)
    assert out["1"] == [10, 20, 30, 40]


def test_scores_exact_ordering():
    a = {"1": [1, 2, 3]}
    b = {"1": [3, 2, 1]}
    # k=60: 1 and 3 -> 1/61 + 1/63 = 0.032266 beat 2 -> 2/62 = 0.032258
    s2 = 2 / 62
    s13 = 1 / 61 + 1 / 63
    assert s13 > s2
    assert rrf_fuse([a, b], k=60)["1"] == [1, 3, 2]


def test_weights_change_order():
    a = {"1": [1, 2]}
    b = {"1": [2, 1]}
    assert rrf_fuse([a, b], [1.0, 1.0], k=10)["1"] == [1, 2]  # tie, smaller id
    assert rrf_fuse([a, b], [1.0, 0.5], k=10)["1"] == [1, 2]
    assert rrf_fuse([a, b], [0.5, 1.0], k=10)["1"] == [2, 1]


def test_document_missing_from_one_list_contributes_zero():
    a = {"1": [1, 2]}
    b = {"1": [3]}
    # k=1: 1 -> 1/2, 2 -> 1/3, 3 -> 1/2 ; 1 and 3 tie on score and best rank -> smaller id first
    assert rrf_fuse([a, b], k=1)["1"] == [1, 3, 2]
    # doc only in the weak list loses to a doc ranked 1st in the strong list
    assert rrf_fuse([a, b], [1.0, 0.1], k=1)["1"] == [1, 2, 3]


def test_tie_break_prefers_better_best_rank_then_id():
    a = {"1": [5, 9]}
    b = {"1": [9, 5]}
    c = {"1": [7]}
    # k=1: 5 -> 1/2 + 1/3, 9 -> 1/3 + 1/2 (equal), 7 -> 1/2; 5 and 9 both best rank 1 -> id order
    assert rrf_fuse([a, b], k=1)["1"] == [5, 9]
    p = {"1": [0, 8, 6]}  # 8 at rank 2
    q = {"1": [1, 8]}  # 8 at rank 2
    out = rrf_fuse([p, q], k=1)["1"]
    assert out[0] == 8  # 2/3 beats 1/2
    # deterministic: repeated call and input list order do not change ties
    assert rrf_fuse([p, q], k=1) == rrf_fuse([p, q], k=1)


def test_tie_break_by_best_rank():
    # doc 50: rank 1 in A (w=1, k=1) -> 1/2; doc 10: rank 2 in B (w=1.5) -> 1.5/3 = 1/2 (exact in floats).
    # Equal fused score; 50 has the better best rank so it beats the smaller id 10.
    a = {"1": [50]}
    b = {"1": [99, 10]}
    assert rrf_fuse([a, b], [1.0, 1.5], k=1)["1"] == [99, 50, 10]


def test_k_effect():
    # small k rewards a top rank, large k rewards appearing in several lists
    x = {"1": [1, 7, 2]}
    y = {"1": [3, 8, 2]}
    # doc 1: 1/(k+1); doc 2: 2/(k+3)
    assert rrf_fuse([x, y], k=1)["1"][0] == 1  # 1/2 vs 2/4: tie on score, best rank 1 beats 3
    assert rrf_fuse([x, y], k=100)["1"][0] == 2  # 1/101 < 2/103
    assert rrf_fuse([x, y], k=10)["1"][0] == 2  # 1/11 < 2/13


def test_top_n_and_output_format():
    a = {"7": list(range(10, 0, -1))}
    out = rrf_fuse([a, a], k=60, top_n=3)
    assert list(out) == ["7"] and out["7"] == [10, 9, 8]
    assert all(isinstance(f, int) for f in out["7"])


def test_ids_are_normalised():
    a = {1: ["5", "6"]}
    b = {"1": [6, 5]}
    out = rrf_fuse([a, b], k=60)
    assert list(out) == ["1"] and out["1"] == [5, 6]


def test_mismatched_post_sets_raise():
    with pytest.raises(ValueError):
        rrf_fuse([{"1": [1]}, {"1": [1], "2": [1]}])
    with pytest.raises(ValueError):
        rrf_fuse([{"1": [1]}, {"2": [1]}])


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        rrf_fuse([])
    with pytest.raises(ValueError):
        rrf_fuse([{"1": [1]}], weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        rrf_fuse([{"1": [1]}], k=0)


def test_single_run_keeps_order():
    assert rrf_fuse([{"1": [4, 2, 9]}], k=60)["1"] == [4, 2, 9]


def test_duplicates_inside_a_list_count_once():
    assert rrf_fuse([{"1": [1, 1, 2]}], k=1)["1"] == [1, 2]


# ---- smoke test on the public sample ------------------------------------------------------
SAMPLE_PREDS = [os.path.join(ROOT, "results", r, "predictions.json") for r in ("bm25_sample_eng", "dense_sample_eng")]


@pytest.mark.skipif(
    not (all(os.path.isfile(p) for p in SAMPLE_PREDS) and os.path.isdir(os.path.join(ROOT, "data", "raw", "sample"))),
    reason="sample data or sample predictions not present locally",
)
def test_sample_fusion_smoke(monkeypatch, tmp_path):
    import run_fusion
    import yaml

    with open(os.path.join(ROOT, "configs", "rrf_sample_eng.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    real_resolve = run_fusion.resolve

    def resolve(path):  # outputs of this test go to tmp_path, inputs are read from the real results/
        norm = path.replace("\\", "/")
        if norm.startswith("results/") and not norm.endswith("/predictions.json") or cfg["run_name"] in norm:
            return str(tmp_path / norm.replace("/", "_"))
        return real_resolve(path)

    monkeypatch.setattr(run_fusion, "resolve", resolve)
    rec = run_fusion.run_one(cfg)
    assert 0.0 <= rec["headline_s_at_10"] <= 1.0
    r = rec["candidate_recall"]
    assert r["s_at_20"] <= r["s_at_50"] <= r["s_at_100"]
    assert rec["headline_s_at_10"] <= r["s_at_20"]
    assert rec["track"] == "-" and rec["split"] == "sample"
    assert (tmp_path / ("results_" + cfg["run_name"]) / "metrics.json").is_file()


def test_test_split_is_refused():
    import run_fusion

    with pytest.raises(SystemExit):
        run_fusion.run_one({"eval_split": "test", "inputs": [], "rrf_k": 60})


def _units():
    return [{"lang": "eng", "post_ids": [1, 2], "pool_fc_ids": list(range(100, 130))}]


def _ok_run():
    return {"1": list(range(100, 125)), "2": list(range(105, 130))}


def test_validate_inputs_accepts_valid_runs():
    import run_fusion
    run_fusion.validate_inputs(["a", "b"], [_ok_run(), _ok_run()], _units(), {"1", "2"})


def test_out_of_pool_id_deep_in_one_input_raises_and_names_run():
    # reviewer scenario: an out-of-pool id at rank 100 would be cut off by top_n after fusion
    import run_fusion
    bad = _ok_run()
    bad["1"] = list(range(100, 130)) + list(range(200, 269)) + [999999]  # 69 out-of-pool ids, then 999999
    assert len(bad["1"]) == 100
    with pytest.raises(ValueError, match=r"input run bad_run.*outside the pool"):
        run_fusion.validate_inputs(["good_run", "bad_run"], [_ok_run(), bad], _units(), {"1", "2"})


def test_input_with_wrong_post_set_names_run():
    import run_fusion
    with pytest.raises(ValueError, match="input run short_run"):
        run_fusion.validate_inputs(["short_run"], [{"1": list(range(100, 125))}], _units(), {"1", "2"})


def test_top_n_below_recall_depth_raises():
    import run_fusion
    run_fusion.check_top_n(100)
    with pytest.raises(ValueError, match="top_n=50"):
        run_fusion.check_top_n(50)
    # also enforced by run_one before any input is read
    with pytest.raises(ValueError, match="top_n=50"):
        run_fusion.run_one({"inputs": [], "rrf_k": 60, "top_n": 50})

def _deep_units():
    return [{"lang": "eng", "post_ids": [1, 2], "pool_fc_ids": list(range(1000, 1120))}]


def _deep_bad_run():
    """Ranks 1-99 all in the pool; ONLY rank 100 is out of the pool."""
    ok = {"1": list(range(1000, 1100)), "2": list(range(1000, 1100))}
    bad = {"1": list(range(1000, 1099)) + [999999], "2": list(range(1000, 1100))}
    assert all(f in range(1000, 1120) for f in bad["1"][:99]) and len(bad["1"]) == 100
    return ok, bad


def test_only_rank_100_out_of_pool_is_caught_and_names_run():
    import run_fusion
    ok, bad = _deep_bad_run()
    run_fusion.validate_inputs(["good_run"], [ok], _deep_units(), {"1", "2"})
    with pytest.raises(ValueError, match=r"input run bad_run.*outside the pool"):
        run_fusion.validate_inputs(["good_run", "bad_run"], [ok, bad], _deep_units(), {"1", "2"})


def test_run_one_rejects_rank_100_out_of_pool_input(monkeypatch):
    import run_fusion
    ok, bad = _deep_bad_run()
    by_name = {"good_run": ok, "bad_run": bad}
    monkeypatch.setattr(run_fusion, "resolve", lambda p: p)
    monkeypatch.setattr(run_fusion, "eval_units", lambda *a, **k: _deep_units())
    monkeypatch.setattr(run_fusion, "load_reference", lambda *a, **k: {"1": [1000], "2": [1000]})
    monkeypatch.setattr(run_fusion, "load_inputs", lambda cfg: (
        [by_name[i["run"]] for i in cfg["inputs"]], [float(i["weight"]) for i in cfg["inputs"]]))
    cfg = {"run_name": "tmp_should_not_exist", "data_dir": "x", "track": "monolingual", "eval_split": "dev",
           "inputs": [{"run": "good_run", "weight": 1.0}, {"run": "bad_run", "weight": 1.0}],
           "rrf_k": 60, "top_n": 100}
    with pytest.raises(ValueError, match=r"input run bad_run.*outside the pool"):
        run_fusion.run_one(cfg)
    assert not os.path.exists(os.path.join(ROOT, "results", "tmp_should_not_exist"))


def test_run_one_writes_scores_json_aligned_with_predictions(monkeypatch, tmp_path):
    import run_fusion
    from src.temporal import rrf_scores

    ids = list(range(1000, 1100))
    run_a = {"1": ids, "2": ids[::-1]}
    run_b = {"1": ids[1:] + ids[:1], "2": ids}
    by_name = {"a": run_a, "b": run_b}
    monkeypatch.setattr(run_fusion, "resolve", lambda p: str(tmp_path / p))
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(run_fusion, "eval_units", lambda *a, **k: _deep_units())
    monkeypatch.setattr(run_fusion, "load_reference", lambda *a, **k: {"1": [1000], "2": [1000]})
    monkeypatch.setattr(run_fusion, "load_inputs", lambda cfg: (
        [by_name[i["run"]] for i in cfg["inputs"]], [float(i["weight"]) for i in cfg["inputs"]]))
    cfg = {"run_name": "fx_scores", "data_dir": "x", "track": "monolingual", "eval_split": "dev",
           "inputs": [{"run": "a", "weight": 1.0}, {"run": "b", "weight": 0.5}], "rrf_k": 60, "top_n": 100}
    run_fusion.run_one(cfg)
    out = tmp_path / "results" / "fx_scores"
    preds = json.loads((out / "predictions.json").read_text())
    scores = json.loads((out / "scores.json").read_text())
    full = rrf_scores([run_a, run_b], [1.0, 0.5], 60)
    assert set(scores) == set(preds)
    for p, fcs in preds.items():
        assert [int(f) for f in scores[p]] == fcs  # same candidates, same saved order
        assert all(scores[p][str(f)] == full[p][f] for f in fcs)  # full precision survives the JSON round trip
        vals = list(scores[p].values())
        assert all(a >= b for a, b in zip(vals, vals[1:]))
