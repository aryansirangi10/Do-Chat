# Multi-stage production Dockerfile for DocChat FastAPI backend (ARM64 + AMD64).

# ── Stage 1: Dependency wheel/venv builder ─────────────────────────────────────
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv

RUN python -m venv "${VIRTUAL_ENV}"
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

WORKDIR /build
COPY backend/requirements.txt /build/requirements.txt

# Install pinned dependencies (CPU-only PyTorch wheel keeps image smaller & portable on ARM64/AMD64).
RUN pip install --upgrade pip \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r /build/requirements.txt

# ── Stage 2: Hardened non-root runtime ─────────────────────────────────────────
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    HOME=/home/dochat \
    HF_HOME=/tmp/hf_cache \
    TORCH_HOME=/tmp/torch_cache \
    TIKTOKEN_CACHE_DIR=/tmp/tiktoken_cache \
    DOCHAT_API_PORT=8000

# System libraries required for OCR fallback (tesseract + poppler) and clean runtime.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        poppler-utils \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && rm -rf /usr/local/lib/python3.12/site-packages/pip* \
              /usr/local/lib/python3.12/ensurepip/_bundled/* \
              /usr/local/bin/pip* \
    && groupadd --gid 10001 dochat \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin dochat

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=10001:10001 backend/ /app/backend/
COPY --chown=10001:10001 alembic.ini /app/alembic.ini
COPY --chown=10001:10001 pyproject.toml /app/pyproject.toml

RUN mkdir -p /app/data/uploads /app/data/faiss_index \
    && chown -R 10001:10001 /app/data

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).read()"]

# Exec form ensures PID 1 receives SIGTERM directly for graceful shutdown.
# Migrations run in a dedicated one-shot Compose service, NEVER inside every replica.
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
