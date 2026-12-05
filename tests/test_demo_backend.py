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


# ---- abuse protection, headers, runtime config ----

import threading  # noqa: E402

from demo.backend.guard import ConcurrencyGate, GuardConfig, RateLimiter  # noqa: E402


def make_client(encoder=None, frontend_dir="/nonexistent", raise_exc=True, **cfg):
    assets, _ = make_assets()
    app = create_app(SearchEngine(assets, encoder or FakeEncoder()), frontend_dir=frontend_dir,
                     guard_config=GuardConfig(**cfg))
    return TestClient(app, raise_server_exceptions=raise_exc)


def test_rate_limit_429_with_retry_after():
    with make_client(rate_per_min=3) as c:
        for _ in range(3):
            assert c.get("/api/search", params={"q": "abc"}).status_code == 200
        r = c.get("/api/search", params={"q": "abc"})
        assert r.status_code == 429
        assert int(r.headers["retry-after"]) >= 1
        assert "detail" in r.json()
        assert c.get("/api/health").status_code == 200  # only /api/search is limited


def test_rate_limit_is_per_client_and_xff_ignored_without_trust():
    with make_client(rate_per_min=1, trust_proxy=False) as c:
        assert c.get("/api/search", params={"q": "abc"}, headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
        # a spoofed header must not give a fresh budget
        assert c.get("/api/search", params={"q": "abc"}, headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 429


def test_rate_limit_uses_rightmost_xff_with_trust():
    with make_client(rate_per_min=1, trust_proxy=True) as c:
        h = lambda ip: {"X-Forwarded-For": f"9.9.9.9, {ip}"}  # noqa: E731  left part is client-controlled
        assert c.get("/api/search", params={"q": "abc"}, headers=h("1.1.1.1")).status_code == 200
        assert c.get("/api/search", params={"q": "abc"}, headers=h("1.1.1.1")).status_code == 429
        assert c.get("/api/search", params={"q": "abc"}, headers=h("2.2.2.2")).status_code == 200
        # no header: falls back to the TCP peer
        assert c.get("/api/search", params={"q": "abc"}).status_code == 200
        assert c.get("/api/search", params={"q": "abc"}).status_code == 429


def test_rate_limiter_window_and_bounded_memory():
    now = [0.0]
    rl = RateLimiter(limit=2, window=60, max_keys=5, clock=lambda: now[0])
    assert rl.check("a") is None and rl.check("a") is None
    assert rl.check("a") == 60
    now[0] = 61
    assert rl.check("a") is None  # window slid
    for i in range(50):
        rl.check(f"client{i}")
    assert len(rl) <= 5


class SlowEncoder(FakeEncoder):
    def __init__(self):
        super().__init__()
        self.started, self.release = threading.Event(), threading.Event()

    def encode(self, text):
        self.started.set()
        self.release.wait(10)
        return super().encode(text)


def test_503_when_queue_is_full():
    enc = SlowEncoder()
    with make_client(enc, max_concurrent=1, max_queue=0, rate_per_min=100) as c:
        out = []
        t = threading.Thread(target=lambda: out.append(c.get("/api/search", params={"q": "abc"}).status_code))
        t.start()
        assert enc.started.wait(5)
        r = c.get("/api/search", params={"q": "abc"})
        assert r.status_code == 503 and r.headers["retry-after"] and "detail" in r.json()
        enc.release.set()
        t.join(10)
        assert out == [200]
        assert c.get("/api/search", params={"q": "abc"}).status_code == 200  # slot was released


def test_gate_queue_semantics():
    g = ConcurrencyGate(1, 1, timeout=0.05)
    assert g.acquire()  # holder
    assert g.acquire() is False  # queued, timed out
    g._waiting = 1
    assert g.acquire() is False  # queue full: rejected immediately
    g._waiting = 0
    g.release()
    assert g.acquire()


def test_gate_releases_slot_on_engine_error():
    class Boom(FakeEncoder):
        def encode(self, text):
            raise RuntimeError("x")

    with make_client(Boom(), raise_exc=False, max_concurrent=1, max_queue=0) as c:
        assert c.get("/api/search", params={"q": "abc"}).status_code == 500
        assert c.get("/api/search", params={"q": "abc"}).status_code == 500  # not 503: slot released


def test_security_headers_on_all_responses(tmp_path):
    (tmp_path / "index.html").write_text("<html>index</html>")
    with make_client(frontend_dir=str(tmp_path)) as c:
        for path in ("/", "/api/health", "/api/config", "/api/search?q=ab", "/api/nothing"):
            r = c.get(path)
            assert r.headers["x-content-type-options"] == "nosniff", path
            assert r.headers["referrer-policy"] == "no-referrer", path
            csp = r.headers["content-security-policy"]
            assert "script-src 'self'" in csp and "'unsafe-inline'" not in csp.split("style-src-attr")[0], path
            assert "frame-ancestors" in csp and "huggingface.co" in csp and "*.hf.space" in csp, path
            assert "x-frame-options" not in r.headers


def test_no_query_or_ip_in_logs(caplog):
    caplog.set_level("DEBUG")
    with make_client(rate_per_min=1, trust_proxy=True) as c:
        h = {"X-Forwarded-For": "203.0.113.77"}
        c.get("/api/search", params={"q": "very secret words"}, headers=h)
        c.get("/api/search", params={"q": "very secret words"}, headers=h)
    server = " | ".join(r.getMessage() for r in caplog.records if not r.name.startswith(("httpx", "httpcore", "asyncio")))
    assert "demo" in {r.name for r in caplog.records} and "secret" not in server and "203.0.113.77" not in server


def test_config_endpoint(monkeypatch):
    monkeypatch.delenv("FEEDBACK_URL", raising=False)
    with make_client() as c:
        j = c.get("/api/config").json()
        assert j["feedback_url"] is None and j["n"] == 30 and j["model"]
    monkeypatch.setenv("FEEDBACK_URL", "https://forms.example.org/f?x=1")
    with make_client() as c:
        assert c.get("/api/config").json()["feedback_url"] == "https://forms.example.org/f?x=1"
    for bad in ("javascript:alert(1)", "ftp://x.org/f", "not a url", "//x.org/f", "https://"):
        monkeypatch.setenv("FEEDBACK_URL", bad)
        with make_client() as c:
            assert c.get("/api/config").json()["feedback_url"] is None, bad


def test_guard_config_from_env(monkeypatch):
    for k in ("DEMO_MAX_CONCURRENT", "DEMO_MAX_QUEUE", "DEMO_RATE_PER_MIN", "DEMO_TRUST_PROXY"):
        monkeypatch.delenv(k, raising=False)
    d = GuardConfig.from_env()
    assert (d.max_concurrent, d.max_queue, d.rate_per_min, d.trust_proxy) == (2, 8, 20, False)
    monkeypatch.setenv("DEMO_MAX_CONCURRENT", "4")
    monkeypatch.setenv("DEMO_MAX_QUEUE", "oops")
    monkeypatch.setenv("DEMO_TRUST_PROXY", "1")
    e = GuardConfig.from_env()
    assert (e.max_concurrent, e.max_queue, e.trust_proxy) == (4, 8, True)
