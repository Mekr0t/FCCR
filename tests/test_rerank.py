"""Unit tests for cross-encoder reranking (src/rerank/cross_encoder.py, scripts/run_rerank.py).

Everything except the last test runs without a model: a fake scorer stands in for the
cross-encoder and a tiny synthetic split (no dataset text) stands in for the official release.
"""

import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_rerank as rr  # noqa: E402
from src.rerank.cross_encoder import (  # noqa: E402
    CrossEncoderScorer,
    ScoreStore,
    pair_hash,
    rerank_all,
    rerank_post,
    score_pairs,
)

# ---------------------------------------------------------------------------
# rerank_post / rerank_all
# ---------------------------------------------------------------------------


def test_ce_reorders_head_and_keeps_tail():
    cands = [1, 2, 3, 4, 5]
    ce = {1: 0.1, 2: 0.9, 3: 0.5}
    assert rerank_post(cands, ce, 3, "ce") == [2, 3, 1, 4, 5]


def test_ce_ties_keep_fused_order():
    assert rerank_post([7, 8, 9], {7: 0.0, 8: 1.0, 9: 1.0}, 3, "ce") == [8, 9, 7]


def test_n_larger_than_list():
    assert rerank_post([1, 2], {1: 0.0, 2: 1.0}, 5, "ce") == [2, 1]


def test_rrf_hand_computed():
    # fused order 1,2,3; ce order 3,2,1. k=1: 1 -> 1/2+1/4, 2 -> 1/3+1/3, 3 -> 1/4+1/2
    # 1 and 3 tie at 0.75 > 2 at 0.667; tie broken by better fused rank -> 1 before 3
    ce = {1: 0.0, 2: 0.5, 3: 1.0}
    assert rerank_post([1, 2, 3], ce, 3, "rrf", rrf_k=1) == [1, 3, 2]
    # w_ce=2: 1 -> 2/4+1/2 = 1, 2 -> 2/3+1/3 = 1, 3 -> 2/2+1/4 = 1.25; the ce favourite wins,
    # the 1/2 tie keeps the fused order
    assert rerank_post([1, 2, 3], ce, 3, "rrf", rrf_k=1, w_ce=2.0) == [3, 1, 2]


def test_interp_endpoints_and_middle():
    cands = [1, 2, 3]
    ce = {1: 0.0, 2: 10.0, 3: 5.0}
    assert rerank_post(cands, ce, 3, "interp", alpha=0.0) == [1, 2, 3]  # fused order
    assert rerank_post(cands, ce, 3, "interp", alpha=1.0) == [2, 3, 1]  # ce order
    # alpha 0.5: ce minmax 0, 1, .5; lin 1, .5, 0 -> 1: .5, 2: .75, 3: .25
    assert rerank_post(cands, ce, 3, "interp", alpha=0.5) == [2, 1, 3]


def test_interp_constant_scores_keep_fused_order():
    assert rerank_post([4, 5, 6], {4: 1.0, 5: 1.0, 6: 1.0}, 3, "interp", alpha=0.9) == [4, 5, 6]


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        rerank_post([1], {1: 0.0}, 1, "bogus")
    with pytest.raises(ValueError):
        rerank_post([1], {1: 0.0}, 0, "ce")
    with pytest.raises(ValueError):
        rerank_post([1], {1: 0.0}, 1, "rrf", rrf_k=0)
    with pytest.raises(ValueError):
        rerank_post([1], {1: 0.0}, 1, "interp", alpha=1.5)


def test_rerank_all_format_and_only_head_scores_needed():
    cands = {5: ["10", "11", "12"]}
    scores = {("5", "10"): 0.0, ("5", "11"): 1.0}  # no score for 12: only the head (n=2) is read
    assert rerank_all(cands, scores, 2, method="ce") == {"5": [11, 10, 12]}


# ---------------------------------------------------------------------------
# ScoreStore / score_pairs
# ---------------------------------------------------------------------------


class FakeScorer:
    """Scores a pair by a lookup on (post text, fc text), else on the fc text; counts calls."""

    device = "cpu"

    def __init__(self, table=None):
        self.table = table or {}
        self.n_pairs = 0

    def score(self, pairs, sort=True):
        self.n_pairs += len(pairs)
        return [float(self.table.get((a, b), self.table.get(b, 0.0))) for a, b in pairs]

    def sync(self):
        pass


def test_store_roundtrip_and_hash_invalidation(tmp_path):
    st = ScoreStore(str(tmp_path / "s"), "m", 512)
    h = pair_hash("post", "fc")
    st.add([(1, 2, h, 0.25)])
    st2 = ScoreStore(str(tmp_path / "s"), "m", 512)
    assert st2.lookup(1, 2, h) == 0.25
    assert st2.lookup("1", "2", h) == 0.25
    assert st2.lookup(1, 2, pair_hash("post", "changed")) is None


def test_store_rejects_other_model(tmp_path):
    ScoreStore(str(tmp_path / "s"), "m", 512).add([(1, 2, 3, 0.0)])
    with pytest.raises(ValueError):
        ScoreStore(str(tmp_path / "s"), "other", 512)


def test_store_rejects_cache_without_raw_logits(tmp_path):
    # a cache written before the switch to raw logits (no "activation" in meta) must not be reused
    d = tmp_path / "s"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({"model": "m", "max_length": 512}))
    with pytest.raises(ValueError):
        ScoreStore(str(d), "m", 512)


def test_store_dir_names_the_activation():
    from src.rerank.cross_encoder import store_dir

    assert "_identity" in store_dir("/r", "BAAI/bge-reranker-v2-m3", 512, "train_dev_sets", "eng")


def test_scorer_requests_raw_logits_and_keeps_order():
    """predict() must get an identity activation (fp16 sigmoid saturates logits > ~8 to 1.0)."""
    torch = pytest.importorskip("torch")

    class FakeModel:
        def __init__(self):
            self.kwargs = None

        def predict(self, pairs, **kwargs):
            self.kwargs = kwargs
            return torch.tensor([float(len(b)) for _, b in pairs]).half().numpy()  # logits > 8 in fp16

    sc = CrossEncoderScorer(device="cpu")
    sc._model = FakeModel()
    pairs = [("p", "x" * 9), ("p", "x" * 13), ("p", "x" * 11)]
    out = sc.score(pairs)
    assert isinstance(sc._model.kwargs["activation_fn"], torch.nn.Identity)
    assert list(out) == [9.0, 13.0, 11.0]  # input order restored, no saturation


def test_store_skips_truncated_line(tmp_path):
    st = ScoreStore(str(tmp_path / "s"), "m", 512)
    st.add([(1, 2, 3, 0.5)])
    with open(st.path, "a", encoding="utf-8") as f:
        f.write('{"p": "1", "f": "9", "h"')  # crash mid-write
    st2 = ScoreStore(str(tmp_path / "s"), "m", 512)
    assert len(st2) == 1 and st2.lookup(1, 9, 0) is None


def test_score_pairs_uses_cache(tmp_path):
    st = ScoreStore(str(tmp_path / "s"), "m", 512)
    sc = FakeScorer({"a": 1.0, "b": 2.0})
    items = [(1, 10, "p", "a"), (1, 11, "p", "b")]
    out, info = score_pairs(sc, st, items, log=lambda *_: None)
    assert out == {("1", "10"): 1.0, ("1", "11"): 2.0}
    assert info["n_scored"] == 2 and sc.n_pairs == 2
    out2, info2 = score_pairs(sc, ScoreStore(str(tmp_path / "s"), "m", 512), items, log=lambda *_: None)
    assert out2 == out and info2["n_cached"] == 2 and info2["n_scored"] == 0 and sc.n_pairs == 2


# ---------------------------------------------------------------------------
# run_one / sweep / summary / latency on a synthetic split
# ---------------------------------------------------------------------------

POOL = list(range(1000, 1120))  # 120 fact-checks
GOLD = {1: {1050}, 2: {1099}}  # gold sits at rank 51 and 100 of the candidate lists


def _synthetic(tmp_path, monkeypatch):
    posts = pd.DataFrame(
        {"text": [("p1", "p1 en", []), ("p2", "p2 en", [])], "ocr": [[], []]}, index=[1, 2])
    fcs = pd.DataFrame(
        {"claim": [(f"c{f}", f"c{f} en", []) for f in POOL], "title": [("", "", []) for _ in POOL]}, index=POOL)
    units = [{"lang": "eng", "post_ids": [1, 2], "pool_fc_ids": POOL}]
    gold = {p: set(v) for p, v in GOLD.items()}
    langs = {1: "eng", 2: "eng"}
    os.makedirs(tmp_path / "results" / "cand_mono_dev_x")
    cands = {"1": POOL[:100], "2": POOL[:100]}
    with open(tmp_path / "results" / "cand_mono_dev_x" / "predictions.json", "w") as f:
        json.dump(cands, f)
    monkeypatch.setattr(rr, "resolve", lambda p: p if os.path.isabs(p) else str(tmp_path / p))
    monkeypatch.setattr(rr, "ROOT", str(tmp_path))
    return posts, fcs, units, gold, langs


def _cfg(**kw):
    cfg = {"run_name": "rerank_mono_dev_eng_n100_ce", "data_dir": "data/train_dev_sets", "track": "monolingual",
           "eval_split": "dev", "candidates": "cand_mono_dev_x", "model": "fake/model", "model_label": "fake",
           "max_length": 512, "batch_size": 4, "k": 10, "top_n": 100, "text_variant": "eng", "rerank_n": 100,
           "method": "ce"}
    cfg.update(kw)
    return cfg


def _gold_scorer():
    return FakeScorer({("p1 en", "c1050 en"): 5.0, ("p2 en", "c1099 en"): 5.0})


def test_run_one_end_to_end(tmp_path, monkeypatch):
    data = _synthetic(tmp_path, monkeypatch)
    sc = _gold_scorer()
    rec = rr.run_one(_cfg(), scorer=sc, data=data)
    assert rec["candidates_s_at_10"] == 0.0 and rec["headline_s_at_10"] == 1.0
    assert rec["candidate_recall"]["s_at_100"] == 1.0 and rec["candidate_recall"]["s_at_50"] == 0.0
    preds = json.load(open(tmp_path / "results" / "rerank_mono_dev_eng_n100_ce" / "predictions.json"))
    assert preds["1"][0] == 1050 and preds["2"][0] == 1099 and len(preds["1"]) == 100
    assert "rerank_mono_dev_eng_n100_ce" in open(tmp_path / "results" / "results.md").read()
    # N=50 reuses the cache and cannot reach gold at ranks 51/100
    rec50 = rr.run_one(_cfg(run_name="rerank_mono_dev_eng_n50_ce", rerank_n=50), scorer=sc, data=data)
    assert rec50["scoring"]["n_scored"] == 0 and sc.n_pairs == 200
    assert rec50["headline_s_at_10"] == 0.0


def test_run_one_refuses_test_split(tmp_path, monkeypatch):
    data = _synthetic(tmp_path, monkeypatch)
    with pytest.raises(SystemExit):
        rr.run_one(_cfg(eval_split="test"), scorer=_gold_scorer(), data=data)


def test_candidates_shorter_than_top_n_raise(tmp_path, monkeypatch):
    data = _synthetic(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        rr.run_one(_cfg(top_n=110), scorer=_gold_scorer(), data=data)
    with pytest.raises(ValueError):
        rr.run_one(_cfg(rerank_n=120, top_n=100), scorer=_gold_scorer(), data=data)


def test_out_of_pool_candidate_raises(tmp_path, monkeypatch):
    posts, fcs, units, gold, langs = _synthetic(tmp_path, monkeypatch)
    small = [{**units[0], "pool_fc_ids": POOL[:99]}]  # rank 100 of every list is now out of the pool
    with pytest.raises(ValueError):
        rr.run_one(_cfg(), scorer=_gold_scorer(), data=(posts, fcs, small, gold, langs))


def test_latency_rejects_short_candidate_lists(tmp_path, monkeypatch):
    data = _synthetic(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        rr.measure_latency(_cfg(), n_posts=2, ns=(20, 50, 120), scorer=_gold_scorer(), data=data)


def _write_sweep(tmp_path, **base):
    os.makedirs(tmp_path / "configs", exist_ok=True)
    sw = {"name_prefix": "rerank_mono_dev", "ns": [20, 50], "text_variants": ["eng"],
          "methods": [{"method": "ce"}],
          "base": {"data_dir": "d", "track": "monolingual", "eval_split": "dev", "candidates": "c", **base}}
    path = tmp_path / "sweep.yaml"
    path.write_text(json.dumps(sw))  # JSON is valid YAML
    return str(path)


def test_sweep_on_test_split_refused_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "resolve", lambda p: p if os.path.isabs(p) else str(tmp_path / p))
    path = _write_sweep(tmp_path, eval_split="test")
    with pytest.raises(SystemExit):
        rr.run_sweep(path, write_configs=True)
    assert os.listdir(tmp_path / "configs") == []


def test_sweep_with_mixed_candidates_refused_before_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "resolve", lambda p: p if os.path.isabs(p) else str(tmp_path / p))
    path = _write_sweep(tmp_path)
    sw = json.loads(open(path).read())
    sw["methods"] = [{"method": "ce"}, {"method": "ce", "candidates": "other"}]
    open(path, "w").write(json.dumps(sw))
    with pytest.raises(SystemExit):
        rr.run_sweep(path, write_configs=True)
    assert os.listdir(tmp_path / "configs") == []


def test_sweep_write_configs_only(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "resolve", lambda p: p if os.path.isabs(p) else str(tmp_path / p))
    rr.run_sweep(_write_sweep(tmp_path), write_configs=True)
    assert sorted(os.listdir(tmp_path / "configs")) == ["rerank_mono_dev_eng_n20_ce.yaml", "rerank_mono_dev_eng_n50_ce.yaml"]


def test_expand_sweep_largest_n_first():
    sw = {"name_prefix": "rerank_mono_dev", "ns": [20, 100, 50], "text_variants": ["eng"],
          "methods": [{"method": "ce"}, {"method": "interp", "alpha": 0.3}], "base": {"k": 10}}
    names = [c["run_name"] for c in rr.expand_sweep(sw)]
    assert names == ["rerank_mono_dev_eng_n100_ce", "rerank_mono_dev_eng_n100_interp_a0.3",
                     "rerank_mono_dev_eng_n50_ce", "rerank_mono_dev_eng_n50_interp_a0.3",
                     "rerank_mono_dev_eng_n20_ce", "rerank_mono_dev_eng_n20_interp_a0.3"]


def test_summary_and_latency(tmp_path, monkeypatch):
    data = _synthetic(tmp_path, monkeypatch)
    sc = _gold_scorer()
    rr.run_one(_cfg(), scorer=sc, data=data)
    rr.run_one(_cfg(run_name="rerank_mono_dev_eng_n50_ce", rerank_n=50), scorer=sc, data=data)
    lat = rr.measure_latency(_cfg(), n_posts=2, ns=(20, 50), scorer=sc, data=data)
    assert set(lat["per_n"]) == {"20", "50"} and lat["n_posts"] == 2
    assert lat["per_n"]["50"]["pairs_per_post"] == [50]
    best = rr.write_summary()
    assert best["monolingual"]["run_name"] == "rerank_mono_dev_eng_n100_ce"
    md = open(tmp_path / "results" / "rerank_dev_ablation.md").read()
    assert "**(best)**" in md and "Runtime per post" in md


# ---------------------------------------------------------------------------
# Real model (GPU only)
# ---------------------------------------------------------------------------


def test_real_cross_encoder_prefers_matching_pair():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sentence_transformers")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (downloads BAAI/bge-reranker-v2-m3 on first use)")
    from src.rerank.cross_encoder import CrossEncoderScorer

    s = CrossEncoderScorer(batch_size=2).score([
        ("The moon landing was faked in a studio.", "Claim: the Apollo 11 moon landing was staged."),
        ("The moon landing was faked in a studio.", "Claim: drinking hot water cures COVID-19."),
    ])
    assert s[0] > s[1]
