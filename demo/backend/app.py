"""FastAPI app of the public demo: /api/health, /api/search and the built React frontend.

Configuration (environment):
  DEMO_ASSETS_DIR  local directory with the exported assets (emb.npy, ids.npy, meta.jsonl, manifest.json)
  DEMO_DATA_REPO   private Hugging Face dataset repo with the same files; needs HF_TOKEN (used when DEMO_ASSETS_DIR is unset)
  DEMO_DEVICE      "cpu" or "cuda" for the query encoder (default: cuda if available, else cpu)
  DEMO_FRONTEND_DIR  built frontend (default: demo/frontend/dist)
  FEEDBACK_URL     optional http(s) link of the feedback form, served by /api/config
  DEMO_MAX_CONCURRENT, DEMO_MAX_QUEUE, DEMO_RATE_PER_MIN, DEMO_TRUST_PROXY: abuse protection, see guard.py
Query text is never logged (testers' privacy): only timings and counts.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Optional
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from demo.backend.engine import MAX_K, Assets, E5Encoder, SearchEngine
from demo.backend.guard import SECURITY_HEADERS, Guard, GuardConfig

log = logging.getLogger("demo")
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FRONTEND = os.path.join(HERE, "..", "frontend", "dist")
MIN_Q, MAX_Q = 3, 1000


def resolve_assets_dir():
    """Local directory with the assets: DEMO_ASSETS_DIR, else a download from the private HF dataset repo."""
    local = os.environ.get("DEMO_ASSETS_DIR")
    if local:
        return local
    repo = os.environ.get("DEMO_DATA_REPO")
    if not repo:
        raise RuntimeError("set DEMO_ASSETS_DIR or DEMO_DATA_REPO")
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=repo, repo_type="dataset", token=os.environ["HF_TOKEN"])


def load_engine():
    assets = Assets.load(resolve_assets_dir())
    encoder = E5Encoder(assets.model)
    encoder.load()
    log.info("loaded %d fact-checks, model %s, device %s", assets.n, assets.model, encoder.device)
    return SearchEngine(assets, encoder)


def valid_feedback_url(value: Optional[str]) -> Optional[str]:
    """The feedback link if it is an absolute http(s) URL, else None (the value is not logged)."""
    value = (value or "").strip()
    u = urlparse(value)
    if u.scheme in ("http", "https") and u.netloc:
        return value
    if value:
        log.warning("FEEDBACK_URL ignored: not an absolute http(s) URL")
    return None


def create_app(engine: Optional[SearchEngine] = None, frontend_dir: Optional[str] = None,
               guard_config: Optional[GuardConfig] = None) -> FastAPI:
    # uvicorn's access log would contain the query string
    logging.getLogger("uvicorn.access").disabled = True

    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = engine if engine is not None else load_engine()
        yield

    app = FastAPI(title="Fact-check retrieval demo", lifespan=lifespan, docs_url=None, redoc_url=None)

    guard = Guard(guard_config or GuardConfig.from_env())
    feedback_url = valid_feedback_url(os.environ.get("FEEDBACK_URL"))

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers[k] = v
        return response

    @app.get("/api/config")
    def config():
        a = app.state.engine.assets
        return {"feedback_url": feedback_url, "n": a.n, "model": a.model}

    @app.get("/api/health")
    def health():
        a = app.state.engine.assets
        return {"ok": True, "n": a.n, "model": a.model, "languages": [l for l, _ in a.languages()]}

    @app.get("/api/search")
    def search(request: Request, q: str = Query(...), k: int = Query(10, ge=1, le=MAX_K),
               lang: Optional[str] = Query(None, max_length=8)):
        guard.check_rate(request)
        q = q.strip()
        if not (MIN_Q <= len(q) <= MAX_Q):
            raise HTTPException(status_code=422, detail=f"q must have {MIN_Q}-{MAX_Q} characters")
        guard.enter()
        try:
            results, timing = app.state.engine.search(q, k=k, lang=(lang or None))
        finally:
            guard.gate.release()
        log.info("search: %d results, encode %.0f ms, search %.0f ms", len(results), timing["encode"], timing["search"])
        return {"results": results, "timing_ms": timing}

    dist = os.path.abspath(frontend_dir or os.environ.get("DEMO_FRONTEND_DIR") or DEFAULT_FRONTEND)
    index = os.path.join(dist, "index.html")
    if os.path.isfile(index):
        if os.path.isdir(os.path.join(dist, "assets")):
            app.mount("/assets", StaticFiles(directory=os.path.join(dist, "assets")), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(status_code=404)
            candidate = os.path.abspath(os.path.join(dist, path))
            if path and os.path.commonpath([dist, candidate]) == dist and os.path.isfile(candidate):
                return FileResponse(candidate)
            return FileResponse(index)

    return app


app = create_app()
