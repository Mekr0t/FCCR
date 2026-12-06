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

Optional: set `FEEDBACK_URL=<https form url>` when starting the backend; the frontend reads it from `/api/config` at runtime and shows a "Dať spätnú väzbu" link in the footer (nothing is shown when it is unset or not an http(s) URL). `VITE_FEEDBACK_URL` at build time still works as a fallback.

API: `GET /api/health`, `GET /api/config` (`feedback_url`, `n`, `model`), `GET /api/search?q=...&k=10&lang=` (`q` 3 to 1000 characters after stripping, `k` at most 20, `lang` filters by fact-check language).

## Abuse protection (`demo/backend/guard.py`)

| Variable | Default | Effect |
|---|---|---|
| `DEMO_MAX_CONCURRENT` | 2 | searches running at once |
| `DEMO_MAX_QUEUE` | 8 | searches waiting for a slot; beyond that `503` + `Retry-After` (a waiting search gives up after 30 s with 503) |
| `DEMO_RATE_PER_MIN` | 20 | `/api/search` requests per client per 60 s (sliding window); beyond that `429` + `Retry-After` |
| `DEMO_TRUST_PROXY` | unset | `1`: the client is the right-most `X-Forwarded-For` entry (appended by the trusted proxy; earlier entries are client-controlled); otherwise the TCP peer. Set in the Space Dockerfile by `prepare_space.py` |

Limitations: counters are in memory in a single process, so they reset on restart and do not work across several workers; the limiter keeps at most 10,000 clients (stale ones evicted first, then the least recently used), stored only as salted hashes; clients behind one NAT share a budget; whether HF's proxy appends the real client address as the last `X-Forwarded-For` entry should be checked after deployment (see the checks below). Query text and IP addresses are never logged. All responses carry `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer` and a `Content-Security-Policy` (self scripts and styles only, no inline scripts). Framing is controlled by CSP `frame-ancestors 'self' https://huggingface.co https://*.hf.space` instead of `X-Frame-Options: DENY`, because Hugging Face shows Spaces inside an iframe on huggingface.co.

## Docker

```bash
docker build -f demo/Dockerfile -t factcheck-demo .          # from the repository root
docker run --rm -p 7860:7860 \
  -v "$PWD/cache/demo:/data:ro" -e DEMO_ASSETS_DIR=/data \
  -v "$HOME/.cache/huggingface:/home/user/.cache/huggingface" \
  factcheck-demo
```

The mounted HF cache avoids downloading the model (about 2.2 GB) on each start; without it the container downloads it on first start. `--build-arg PRELOAD_MODEL=1` bakes the model into the image instead. The image contains no data. Needs about 4.5 GB of RAM (measured RSS on CPU).

## Deployment as a Hugging Face Docker Space

**Note (2026-12-06):** Hugging Face now refuses to create Docker (and Gradio) Spaces on the free `cpu-basic` hardware without a PRO subscription (`402 Payment Required` on `hf repos create ... --space-sdk docker`). The demo is therefore deployed on Azure Container Apps (next section); the steps below still apply to an account with PRO.

Free CPU Space (2 vCPU, 16 GB). Replace `<user>` with your HF user or organisation. The `hf` commands were checked against `hf --help` of huggingface_hub 1.33 (`hf repo create` still works but is deprecated in favour of `hf repos create`).

1. **Log in** in your own terminal (never paste tokens into chats or commits): `hf auth login`, then `hf auth whoami`.
2. **Private dataset repo with the text-free assets** (`cache/demo/`: `emb.npy`, `ids.npy`, `meta.jsonl`, `manifest.json`):
   ```bash
   hf repos create <user>/fccr-demo-data --repo-type dataset --private
   hf upload <user>/fccr-demo-data cache/demo . --repo-type dataset
   ```
3. **Space repo**: `hf repos create <user>/fccr-demo --repo-type space --space-sdk docker`
4. **Stage and upload the Space folder** (outside the git repository; the script refuses a non-empty folder or one inside a repo):
   ```bash
   python demo/prepare_space.py --out <tmp>/space
   hf upload <user>/fccr-demo <tmp>/space . --repo-type space
   ```
   The staged folder has `Dockerfile` (copy of `demo/Dockerfile` plus `ENV DEMO_TRUST_PROXY=1`), `Dockerfile.dockerignore`, `README.md` with the Space header (`sdk: docker`, `app_port: 7860`), and `demo/` without `node_modules` and `dist`. The Space build context is the repo root, so the `COPY demo/...` lines work unchanged.
5. **Space settings** (Settings, "Variables and secrets"; the build then runs and the Space starts):
   - secret `HF_TOKEN`: a **separate fine-grained token with READ access only, scoped to the dataset repo** `<user>/fccr-demo-data` (not your login token). Create it on huggingface.co/settings/tokens and paste it in the web form, not on a command line.
   - variable `DEMO_DATA_REPO` = `<user>/fccr-demo-data`
   - variable `FEEDBACK_URL` = the feedback form URL (https). Variables can also be set with `hf spaces variables add <user>/fccr-demo -e DEMO_DATA_REPO=<user>/fccr-demo-data -e FEEDBACK_URL=<url>`.
   - optional: `DEMO_RATE_PER_MIN`, `DEMO_MAX_CONCURRENT`, `DEMO_MAX_QUEUE`.
6. **Post-deploy checks** (URL is `https://<user>-fccr-demo.hf.space`):
   - the page loads (also inside the Space page on huggingface.co) and a search returns 10 results; the feedback link appears;
   - `curl -i "<url>/api/search?q=ab"` returns `422`, and the response has the security headers;
   - 25 quick requests, e.g. `for i in $(seq 25); do curl -s -o /dev/null -w "%{http_code} " "<url>/api/search?q=test+claim"; done; echo`, return some `429` (if none do, the proxy's `X-Forwarded-For` is not what `DEMO_TRUST_PROXY` assumes: then every client may share one key or the key is wrong; check before announcing the link);
   - `hf spaces logs <user>/fccr-demo` contains no query text and no IP addresses.
7. **Takedown after grading**: `hf repos delete <user>/fccr-demo --repo-type space` and `hf repos delete <user>/fccr-demo-data --repo-type dataset`, revoke the read token on huggingface.co/settings/tokens, and note the date in issue #13.

The download path (`huggingface_hub.snapshot_download`, `repo_type="dataset"`) is implemented in `demo/backend/app.py` but has not been run against the Hub yet.

## Deployment on Azure Container Apps (used for grading)

`demo/deploy_azure.ps1` (Windows PowerShell 5.1 or PowerShell 7, Azure CLI logged in with `az login`) runs the same image as the Space. It uses the build context from `prepare_space.py`, so `DEMO_TRUST_PROXY=1` is set. The image is built with local Docker (Docker Desktop must be running) and pushed to Azure Container Registry. ACR Tasks (`az acr build`, the `-CloudBuild` switch) are refused on Azure for Students with `TasksOperationsNotAllowed`. The image holds no data and, by default, no model, which keeps the push small. At start-up the container downloads the model (about 2.2 GB) from Hugging Face and the text-free assets from the private HF dataset repo, which is created as in step 2 above. `-PreloadModel` bakes the model into the image instead. Defaults: region `germanywestcentral` (Azure for Students allows only a few regions, see `az policy assignment list`), resource group `fccr-demo-rg`, 3 vCPU / 6 GiB, exactly one replica (no cold starts), pull from the registry with a user-assigned identity (`AcrPull`, no registry password).

1. `.\demo\deploy_azure.ps1 -Action deploy -DataRepo <user>/fccr-demo-data [-FeedbackUrl <https form url>]`. Azure requires a sign-in with MFA for create/update/delete operations from the CLI. If a create step fails with `AADSTS50076`, run `az logout`, then `az config set core.enable_broker_on_windows=false`, then `az login` in your own terminal and try again. This registers the resource providers and creates the group, registry, image, Container Apps environment and app. The app's `hf-token` secret is a placeholder at first. Running it again builds a new image and switches the existing app to it.
2. `.\demo\deploy_azure.ps1 -Action token`. **Run it yourself in your own terminal.** It prompts with hidden input for a fine-grained HF token with read access to the dataset repo only, stores it as the app secret and rolls out a new revision so that the app reads it. The new Container Apps environments are of the Express kind, which refuses `az containerapp revision restart`, so the script changes a dummy env var `DEMO_RESTARTED_AT` instead. The token is never written to a file. The server opens port 7860 only after downloading the assets and loading the model, so the startup probe allows up to 11 minutes.
3. `.\demo\deploy_azure.ps1 -Action status` shows the revisions, the URL (`https://<app>.<hash>.<region>.azurecontainerapps.io`) and `/api/health`.
4. `.\demo\deploy_azure.ps1 -Action check` checks that the page loads, a 2-character query returns 422, a search returns results with the security headers, and 25 quick searches give some 429. It also checks that the last 300 log entries contain neither the test query text nor IPv4-like strings other than uvicorn's bind address `0.0.0.0` (only counts are printed). The logs are read with `--format json`, because the text format crashes `az` on Windows on the download progress bars (`charmap` codec error). Do not share the link until it prints `ALL CHECKS PASSED`.
5. The feedback link can be set or changed later: `az containerapp update -n fccr-demo -g fccr-demo-rg --set-env-vars FEEDBACK_URL=<https form url>`. This creates a new revision, and the new revision downloads the assets again.
6. **Takedown after grading:** `.\demo\deploy_azure.ps1 -Action down` deletes the whole resource group after you type its name. Then delete the HF dataset repo, revoke the read token and note the date in issue #13.

Cost on Azure for Students credit: the app runs all the time (one replica, mostly idle), plus the Basic registry and a little Log Analytics. Check the actual amount in the Azure portal under Cost Management after the first day.

First deployment (2026-12-06): `-Action check` passed. The page loaded; a 2-character query returned 422; a search returned 10 results with the three security headers; 25 quick searches gave 18 × 200 and 7 × 429; the log had 14 entries (start-up only, the server logs nothing per request) with no query text and no client IP. The app reported 272,447 fact-checks.
