# Multi-stage production Dockerfile for DocChat Streamlit frontend (ARM64 + AMD64).

# ── Stage 1: Minimal frontend venv builder ─────────────────────────────────────
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv

RUN python -m venv "${VIRTUAL_ENV}"
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

WORKDIR /build
COPY frontend/requirements.txt /build/requirements.txt

RUN pip install --upgrade pip \
    && pip install --no-cache-dir -r /build/requirements.txt

# ── Stage 2: Minimal non-root runtime ──────────────────────────────────────────
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    HOME=/home/streamlit \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    DOCHAT_API_BASE_URL=http://backend:8000

RUN rm -rf /usr/local/lib/python3.12/site-packages/pip* \
           /usr/local/lib/python3.12/ensurepip/_bundled/* \
           /usr/local/bin/pip* \
    && groupadd --gid 10002 streamlit \
    && useradd --uid 10002 --gid 10002 --create-home --shell /usr/sbin/nologin streamlit

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=10002:10002 frontend/ /app/frontend/
COPY --chown=10002:10002 .streamlit/ /app/.streamlit/
# Include read-only evaluation dashboard loader & persisted reports (no raw datasets/runners).
COPY --chown=10002:10002 evaluation/__init__.py /app/evaluation/__init__.py
COPY --chown=10002:10002 evaluation/dashboard/ /app/evaluation/dashboard/
COPY --chown=10002:10002 evaluation/reports/ /app/evaluation/reports/

USER 10002:10002

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).read()"]

CMD ["streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
