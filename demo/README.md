# Public demo: search for verified claims (issue #13)

A small web app for the SemEval-2025 Task 7 course project. The user pastes a claim or a social-media post (any language) and gets the 10 most similar fact-checks: rank, cosine score, earliest date, fact-check language and a link to the public fact-check. **No dataset text is shown or stored**; the app only knows `fact_check_id`, an embedding, date, URL and language code.

- Backend: FastAPI (`demo/backend/`), multilingual-e5-large encodes the query (`query: ` prefix), exact search over the fp16 passage embeddings of the crosslingual test pool (272,447 fact-checks) held in memory as float32 (about 1.1 GB).
- Frontend: Vite + React + TypeScript (`demo/frontend/`), Slovak UI, served by the backend from `demo/frontend/dist`.
- The access log is disabled and query text is never logged (only timings and counts).

## Run locally

```bash
# 1. export the text-free assets to cache/demo/ (gitignored; needs the local data and cached embeddings)
python scripts/export_demo_assets.py

# 2. backend (model from the local HF cache; DEMO_DEVICE=cpu|cuda, default: cuda if available)
pip install -r requirements.txt            # includes fastapi and uvicorn
HF_HUB_OFFLINE=1 DEMO_ASSETS_DIR=cache/demo uvicorn demo.backend.app:app --port 7860 --no-access-log

# 3a. frontend dev server with hot reload (proxies /api to port 7860), http://localhost:5173
cd demo/frontend && npm ci && npm run dev
# 3b. or build it once; the backend then serves it at http://localhost:7860/
cd demo/frontend && npm ci && npm run build
```

Optional: `VITE_FEEDBACK_URL=<form url> npm run build` shows a "Dať spätnú väzbu" link in the footer.

API: `GET /api/health`, `GET /api/search?q=...&k=10&lang=` (`q` 3 to 1000 characters after stripping, `k` at most 20, `lang` filters by fact-check language).

## Docker

```bash
docker build -f demo/Dockerfile -t factcheck-demo .          # from the repository root
docker run --rm -p 7860:7860 \
  -v "$PWD/cache/demo:/data:ro" -e DEMO_ASSETS_DIR=/data \
  -v "$HOME/.cache/huggingface:/home/user/.cache/huggingface" \
  factcheck-demo
```

The mounted HF cache avoids downloading the model (about 2.2 GB) on each start; without it the container downloads it on first start. `--build-arg PRELOAD_MODEL=1` bakes the model into the image instead. The image contains no data. Needs about 4.5 GB of RAM (measured RSS on CPU).

## Planned deployment (instructions only, not done yet)

Hugging Face Docker Space (free CPU: 2 vCPU, 16 GB):

1. Create a **private dataset repo** and upload only the four files of `cache/demo/` (`emb.npy`, `ids.npy`, `meta.jsonl`, `manifest.json`).
2. Create a Space with SDK Docker. Its repo needs `Dockerfile` (a copy of `demo/Dockerfile`) at the root, the `demo/` folder, `Dockerfile.dockerignore`, and a `README.md` starting with:
   ```yaml
   ---
   title: Vyhľadávanie overených tvrdení
   sdk: docker
   app_port: 7860
   ---
   ```
3. Space secrets: `HF_TOKEN` (read access to the dataset repo) and `DEMO_DATA_REPO=<user>/<repo>`. Optional variable `VITE_FEEDBACK_URL` (build arg) for the feedback form.
4. Takedown after grading: delete the Space and the dataset repo and note the date (issue #13).

The download path (`huggingface_hub.snapshot_download`, `repo_type="dataset"`) is implemented in `demo/backend/app.py` but has not been run.
