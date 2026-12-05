"""Unit tests for scripts/export_demo_assets.py on a tiny fake frame (no real data)."""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import export_demo_assets as ex  # noqa: E402

SECRET = "SECRET-CLAIM-TEXT"


def fake_frame():
    rows = {
        1: ((SECRET, "english " + SECRET, [("spa", 0.9), ("eng", 0.1)]), [(1600000000.0, "https://example.org/a"), (1500000000.0, "https://example.org/b")], (SECRET, "t", [])),
        2: ((SECRET, SECRET, [("eng", 1.0)]), [(None, "not a url")], ""),
        3: ((SECRET, SECRET, []), "", ""),
        4: ((SECRET, SECRET, [("deu", 1.0)]), [(4.0e12, "ftp://x"), ("2021-03-04T10:00:00+00:00", "http://example.org/c")], ""),
    }
    return pd.DataFrame(
        {"claim": [v[0] for v in rows.values()], "instances": [v[1] for v in rows.values()], "title": [v[2] for v in rows.values()]},
        index=pd.Index(list(rows), name="fact_check_id"),
    )


def test_build_meta_fields():
    rows = ex.build_meta(fake_frame(), [1, 2, 3, 4, 99])
    by = {r["id"]: r for r in rows}
    assert by[1] == {"id": 1, "date": "2017-07-14", "url": "https://example.org/a", "lang": "spa"}
    assert by[2] == {"id": 2, "date": None, "url": None, "lang": "eng"}
    assert by[3] == {"id": 3, "date": None, "url": None, "lang": None}
    assert by[4] == {"id": 4, "date": "2021-03-04", "url": "http://example.org/c", "lang": "deu"}
    assert by[99] == {"id": 99, "date": None, "url": None, "lang": None}
    ex.check_no_text(rows)


def test_flat_lang_pair():
    assert ex.first_lang(("a", "b", ("tha", 0.8))) == "tha"


def test_check_no_text_rejects_text():
    with pytest.raises(AssertionError):
        ex.check_no_text([{"id": 1, "date": None, "url": None, "lang": "some claim text here"}])
    with pytest.raises(AssertionError):
        ex.check_no_text([{"id": 1, "date": None, "url": None, "lang": None, "claim": "x"}])


def test_export_writes_files_without_text(tmp_path):
    df = fake_frame()
    ids = np.array([1, 2, 3, 4], dtype=np.int64)
    emb = np.random.default_rng(0).normal(size=(4, 8)).astype(np.float32)
    emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float16)
    meta = {"model": "intfloat/multilingual-e5-large", "prefix": "passage: ", "n": 4, "dim": 8}
    ex.check_embeddings(emb, ids, meta)
    out = tmp_path / "demo"
    rows, manifest = ex.export(df, emb, ids, meta, str(out))
    assert sorted(os.listdir(out)) == ["emb.npy", "ids.npy", "manifest.json", "meta.jsonl"]
    for name in os.listdir(out):
        assert SECRET.encode() not in (out / name).read_bytes()
    assert manifest["n"] == 4 and manifest["dim"] == 8 and set(manifest["sha256"]) == {"emb.npy", "ids.npy", "meta.jsonl"}
    assert manifest["sha256"]["ids.npy"] == ex.sha256(str(out / "ids.npy"))
    lines = [json.loads(x) for x in (out / "meta.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [list(x) for x in lines] == [list(ex.META_COLUMNS)] * 4
    assert np.load(out / "emb.npy").dtype == np.float16


def test_check_embeddings_rejects_unnormalised():
    emb = np.full((3, 4), 2.0, dtype=np.float16)
    with pytest.raises(AssertionError):
        ex.check_embeddings(emb, np.array([1, 2, 3]), {"model": "intfloat/multilingual-e5-large", "prefix": "passage: ", "n": 3, "dim": 4})
