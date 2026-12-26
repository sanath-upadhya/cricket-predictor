# Cricket Predictor web app (Milestone 7): React frontend + FastAPI API
# in one container, serving the Milestone 4 neural ensemble from a
# bundle mounted at /bundle (built by `cricket-predictor build-bundle`,
# never baked into the image: weights and data are not in the repo).
#
#   docker build -t cricket-predictor .
#   docker compose up --detach --wait   (see docker-compose.yml)

# ---- frontend build ---------------------------------------------------
FROM node:22-alpine AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# ---- python runtime -----------------------------------------------------
FROM python:3.13-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    CRICKET_TORCH_THREADS=2 \
    CRICKET_BUNDLE_DIR=/bundle \
    CRICKET_STATIC_DIR=/app/frontend/dist

WORKDIR /app

# CPU-only PyTorch from the PyTorch CPU index (the PyPI Linux wheel
# pulls multi-GB CUDA dependencies). Then the package itself without
# its training dependencies: serving needs polars/pyarrow/numpy and
# FastAPI/uvicorn, not scikit-learn/LightGBM.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3" \
    && pip install "polars>=1.0" "pyarrow>=17" "numpy>=1.26" \
        "fastapi>=0.115" "uvicorn>=0.30"

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-deps .

COPY --from=frontend /build/dist ./frontend/dist

RUN useradd --system --home /app cricket \
    && chown -R cricket:cricket /app
USER cricket

EXPOSE 3400

# Bundle load (encoder refit + snapshot replay) takes tens of seconds;
# start-period keeps the healthcheck from flapping during it.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:3400/api/healthz', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "cricket_predictor.api.app:app", "--host", "0.0.0.0", "--port", "3400", "--workers", "1"]
