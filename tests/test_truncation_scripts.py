"""Input checks of scripts/truncation_ablation.py and the chunk guard of scripts/run_dense_combo.py."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

pytest.importorskip("torch")
import run_dense_combo as rdc  # noqa: E402
import truncation_ablation as ta  # noqa: E402


def test_require_covered_passes_when_all_present():
    ta.require_covered("x", [1, 2, 3], [1, 2])


def test_missing_cache_id_is_an_error():
    cache_ids = [101]  # two-post fixture: post 102 absent from the token-count cache
    with pytest.raises(ValueError, match="102"):
        ta.require_covered("token-count cache", cache_ids, [101, 102])


def test_missing_prediction_row_is_an_error():
    preds = {101: [1, 2, 3]}  # no row for post 102 (would silently count as a miss)
    with pytest.raises(ValueError, match="102"):
        ta.require_covered("predictions of run", preds, [101, 102])


class _Tok:
    """Whitespace tokenizer: one word = one token; specials add 2 when requested."""

    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=True):
        ids = [self.vocab.setdefault(w, len(self.vocab)) for w in text.split()]
        return {"input_ids": ([-1] + ids + [-2]) if add_special_tokens else ids}

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self.vocab.items()}
        return " ".join(inv[i] for i in ids)


class _Enc:
    def __init__(self):
        self.tok = _Tok()
        self.model = type("M", (), {"tokenizer": self.tok})()

    def token_lengths(self, texts):
        return np.array([len(self.tok(t)["input_ids"]) for t in texts], dtype=np.int32)


class _Store:
    seen = None

    def __init__(self, *a, **k):
        pass

    def get(self, encoder, ids, texts, name):
        _Store.seen = texts
        return np.zeros((len(ids), 2), dtype=np.float16), {
            "n": len(ids), "n_embedded": 0, "n_cached": 0, "embed_s": 0.0, "ntok": encoder.token_lengths(texts)}


def test_chunk_posts_long_prefix_stays_within_limit(monkeypatch):
    monkeypatch.setattr(rdc, "EmbeddingStore", _Store)
    enc = _Enc()
    prefix = " ".join(f"pre{i}" for i in range(80)) + " "  # 80-token prefix: 80 + 450 + 2 > 512
    text = " ".join(f"w{i}" for i in range(1200))
    ntok = enc.token_lengths([prefix + text])
    cfg = {"query_prefix": prefix, "max_seq_length": 512, "chunk_size": 450, "chunk_overlap": 50}
    out, info = rdc.chunk_posts(cfg, enc, "toy", [7], [text], ntok)
    assert info["n_chunks_over_max_seq_length"] == 0
    assert info["max_chunk_tokens_with_prefix"] <= 512
    assert max(enc.token_lengths(_Store.seen)) <= 512
    assert out[7].shape[0] == info["n_chunks"] > 2


def test_require_consistent_cache_passes_on_consistent_input():
    ta.require_consistent_cache(np.array([1, 2]), np.array([510, 600]))


def test_require_consistent_cache_fails_on_unequal_lengths():
    with pytest.raises(ValueError, match="2 ids vs 1 token counts"):
        ta.require_consistent_cache(np.array([1, 2]), np.array([510]))


def test_require_consistent_cache_fails_on_duplicate_ids():
    with pytest.raises(ValueError, match="duplicate ids.*101"):
        ta.require_consistent_cache(np.array([101, 101, 102]), np.array([510, 600, 600]))


def _fixture(tmp_path, monkeypatch, cache_ids, pred_rows, ntok=None):
    """Tiny two-post dev fixture wired into truncation_ablation.main (no dataset)."""
    import json

    cache = tmp_path / "cache"
    cache.mkdir()
    np.save(cache / "ids.npy", np.array(cache_ids))
    np.save(cache / "ntok.npy", np.array([600] * len(cache_ids) if ntok is None else ntok))
    run = tmp_path / "results" / "dense_mono_dev_orig"
    run.mkdir(parents=True)
    (run / "predictions.json").write_text(json.dumps({str(p): list(range(10)) for p in pred_rows}))
    monkeypatch.setattr(ta, "ROOT", str(tmp_path))
    monkeypatch.setattr(ta, "CACHE", str(cache))
    monkeypatch.setattr(ta, "OUT", str(tmp_path / "out.md"))
    monkeypatch.setattr(ta, "eval_units", lambda *a, **k: [{"lang": "eng", "post_ids": [101, 102]}])
    monkeypatch.setattr(ta, "load_reference", lambda *a, **k: {"101": [1], "102": [2]})


def test_main_fails_when_cache_misses_a_post(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch, cache_ids=[101], pred_rows=[101, 102])
    with pytest.raises(ValueError, match="token-count cache.*102"):
        ta.main()


def test_main_fails_when_predictions_miss_a_row(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch, cache_ids=[101, 102], pred_rows=[101])
    with pytest.raises(ValueError, match="predictions of dense_mono_dev_orig.*102"):
        ta.main()


def test_main_fails_when_ntok_shorter_than_ids(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch, cache_ids=[101, 102], pred_rows=[101, 102], ntok=[510])
    with pytest.raises(ValueError, match="2 ids vs 1 token counts"):
        ta.main()


def test_main_fails_on_duplicate_cache_ids(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch, cache_ids=[101, 101, 102], pred_rows=[101, 102], ntok=[510, 600, 600])
    with pytest.raises(ValueError, match="duplicate ids.*101"):
        ta.main()
