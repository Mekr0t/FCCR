# Public demo: FastAPI backend + built React frontend in one container (port 7860, as Hugging Face Docker Spaces expect).
# Build from the repository root:  docker build -f demo/Dockerfile -t factcheck-demo .
# The image contains no dataset files; assets come from DEMO_ASSETS_DIR (mounted) or DEMO_DATA_REPO + HF_TOKEN.

# ---- stage 1: build the frontend ----
FROM node:24-slim AS frontend
WORKDIR /build
COPY demo/frontend/package.json demo/frontend/package-lock.json ./
RUN npm ci
COPY demo/frontend/ ./
ARG VITE_FEEDBACK_URL=""
ENV VITE_FEEDBACK_URL=${VITE_FEEDBACK_URL}
RUN npm run build

# ---- stage 2: backend + built frontend ----
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    DEMO_FRONTEND_DIR=/app/frontend/dist
RUN useradd -m -u 1000 user
WORKDIR /app
COPY demo/backend/requirements.txt ./requirements.txt
# CPU-only torch (same version as the repo); the rest from PyPI
RUN pip install torch==2.11.0 --extra-index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt
COPY demo/__init__.py ./demo/__init__.py
COPY demo/backend/ ./demo/backend/
COPY --from=frontend /build/dist ./frontend/dist
RUN mkdir -p /home/user/.cache/huggingface /data && chown -R user:user /home/user /app /data
USER user
# Optional: bake the model into the image (adds ~2.2 GB):  docker build --build-arg PRELOAD_MODEL=1 ...
ARG PRELOAD_MODEL=0
RUN if [ "$PRELOAD_MODEL" = "1" ]; then python -c "from sentence_transformers import SentenceTransformer as S; S('intfloat/multilingual-e5-large')"; fi
EXPOSE 7860
# no access log: it would record the query strings of testers
CMD ["uvicorn", "demo.backend.app:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log"]
