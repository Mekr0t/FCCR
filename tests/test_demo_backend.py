"""Demo backend tests: fake encoder + tiny fake assets, no model and no data."""

import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from demo.backend.app import create_app
from demo.backend.engine import MAX_K, Assets, SearchEngine

DIM = 4
FIELDS = {"rank", "fact_check_id", "score", "date", "url", "lang"}


class FakeEncoder:
    def __init__(self):
        self.seen = []

    def encode(self, text):
        self.seen.append(text)
        v = np.zeros(DIM, dtype=np.float32)
        v[0] = 1.0
        return v


def make_assets(n=30):
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(n, DIM)).astype(np.float32)
    emb[:, 0] = np.linspace(-1, 1, n)  # first coordinate fixes the ranking against the fake query e_0
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    ids = np.arange(1000, 1000 + n)
    langs = ["eng", "spa", "hin"]
    meta = [{"id": int(i), "date": f"2020-01-{1 + k % 28:02d}" if k % 5 else None,
             "url": f"https://example.org/{i}" if k % 7 else None, "lang": langs[k % 3]}
            for k, i in enumerate(ids)]
    return Assets(emb.astype(np.float16), ids, meta), emb


@pytest.fixture()
def client():
    assets, _ = make_assets()
    with TestClient(create_app(SearchEngine(assets, FakeEncoder()), frontend_dir="/nonexistent")) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    j = r.json()
    assert j["ok"] is True and j["n"] == 30 and j["model"] and set(j["languages"]) == {"eng", "spa", "hin"}


def test_search_order_and_fields(client):
    r = client.get("/api/search", params={"q": "some claim"})
    assert r.status_code == 200
    j = r.json()
    res = j["results"]
    assert len(res) == 10 and [x["rank"] for x in res] == list(range(1, 11))
    assert all(set(x) == FIELDS for x in res)
    scores = [x["score"] for x in res]
    assert scores == sorted(scores, reverse=True)
    _, emb = make_assets()
    assert [x["fact_check_id"] for x in res] == [1000 + i for i in np.argsort(-emb[:, 0])[:10]]
    assert set(j["timing_ms"]) == {"encode", "search"}
    assert all(round(s, 4) == s for s in scores)


def test_scores_are_cosine(client):
    _, emb = make_assets()
    res = client.get("/api/search", params={"q": "abc", "k": 3}).json()["results"]
    for x in res:
        assert abs(x["score"] - emb[x["fact_check_id"] - 1000][0]) < 2e-3  # fp16 rounding


def test_k_limit(client):
    assert len(client.get("/api/search", params={"q": "abc", "k": 3}).json()["results"]) == 3
    assert len(client.get("/api/search", params={"q": "abc", "k": MAX_K}).json()["results"]) == MAX_K
    assert client.get("/api/search", params={"q": "abc", "k": MAX_K + 1}).status_code == 422
    assert client.get("/api/search", params={"q": "abc", "k": 0}).status_code == 422


def test_validation(client):
    assert client.get("/api/search").status_code == 422
    assert client.get("/api/search", params={"q": "ab"}).status_code == 422
    assert client.get("/api/search", params={"q": "   ab   "}).status_code == 422
    assert client.get("/api/search", params={"q": "x" * 1001}).status_code == 422
    assert client.get("/api/search", params={"q": "x" * 1000}).status_code == 200


def test_query_is_stripped():
    assets, _ = make_assets()
    enc = FakeEncoder()
    with TestClient(create_app(SearchEngine(assets, enc), frontend_dir="/nonexistent")) as c:
        c.get("/api/search", params={"q": "  hello world \n"})
    assert enc.seen == ["hello world"]


def test_lang_filter(client):
    res = client.get("/api/search", params={"q": "abc", "lang": "spa", "k": 20}).json()["results"]
    assert len(res) == 10 and {x["lang"] for x in res} == {"spa"}
    assert [x["score"] for x in res] == sorted((x["score"] for x in res), reverse=True)
    assert client.get("/api/search", params={"q": "abc", "lang": "xxx"}).json()["results"] == []


def test_k_larger_than_pool():
    assets, _ = make_assets(5)
    with TestClient(create_app(SearchEngine(assets, FakeEncoder()), frontend_dir="/nonexistent")) as c:
        assert len(c.get("/api/search", params={"q": "abc", "k": 20}).json()["results"]) == 5


def test_response_has_no_text_fields(client):
    j = client.get("/api/search", params={"q": "the secret query text"}).json()
    assert set(j) == {"results", "timing_ms"}
    raw = json.dumps(j)
    assert "secret query text" not in raw
    for x in j["results"]:
        assert set(x) == FIELDS
        assert all(isinstance(v, (int, float, str, type(None))) for v in x.values())


def test_assets_alignment_checked():
    assets, emb = make_assets(3)
    meta = [dict(m) for m in assets.meta]
    meta[0]["id"] = 5
    with pytest.raises(ValueError):
        Assets(emb, assets.ids, meta)


def test_frontend_spa_fallback(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<html>index</html>")
    (tmp_path / "assets" / "a.js").write_text("console.log(1)")
    (tmp_path / "favicon.svg").write_text("<svg/>")
    assets, _ = make_assets()
    with TestClient(create_app(SearchEngine(assets, FakeEncoder()), frontend_dir=str(tmp_path))) as c:
        assert "index" in c.get("/").text
        assert "index" in c.get("/some/route").text
        assert c.get("/assets/a.js").text == "console.log(1)"
        assert c.get("/favicon.svg").text == "<svg/>"
        assert c.get("/api/nothing").status_code == 404
        assert c.get("/api/health").status_code == 200


def test_load_from_exported_dir(tmp_path):
    import hashlib

    assets, emb = make_assets(6)
    np.save(tmp_path / "emb.npy", emb.astype(np.float16))
    np.save(tmp_path / "ids.npy", assets.ids)
    (tmp_path / "meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in assets.meta), encoding="utf-8")
    sha = {n: hashlib.sha256((tmp_path / n).read_bytes()).hexdigest() for n in ("emb.npy", "ids.npy", "meta.jsonl")}
    (tmp_path / "manifest.json").write_text(json.dumps({"model": "m", "prefix": "passage: ", "n": 6, "dim": DIM, "sha256": sha}))
    loaded = Assets.load(str(tmp_path))
    assert loaded.n == 6 and loaded.emb.dtype == np.float32
    (tmp_path / "ids.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        Assets.load(str(tmp_path))
