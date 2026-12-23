# Troubleshooting Guide

Practical diagnosis and fixes for real issues encountered during DocChat development and container verification.

## 1. Docker BuildKit TLS Error (`x509: "auth.docker.io" certificate is not trusted`)

- **Symptom**: `docker build` or `docker buildx build --platform linux/amd64` fails fetching `auth.docker.io/token` even though `curl` and `openssl s_client` verify cleanly (`Verify return code: 0`).
- **Root cause (Stage 9.1)**: On Docker Desktop `29.5.3` with BuildKit `v0.30.0`, BuildKit can fail TLS verification against `auth.docker.io` when resolving uncached remote manifests, while `dockerd` verifies and pulls cleanly.
- **Safe fix (zero TLS bypass)**: Pre-pull the official base image with `dockerd` before building:
  ```bash
  docker pull python:3.12-slim
  # For AMD64 cross-builds on Apple Silicon:
  docker pull --platform linux/amd64 python:3.12-slim
  docker build -f backend/Dockerfile -t dochat-backend:stage10 .
  ```
- **Never** add insecure registries, disable TLS verification, or downgrade HTTPS to HTTP.

## 2. Host Port Already Allocated (`5432` or `8000`)

- **Symptom**: `Bind for 0.0.0.0:8000 failed: port is already allocated` (or `5432`).
- **Fix**: Override ports in `.env` (Compose binds to `127.0.0.1` by default):
  ```env
  POSTGRES_PORT=5433
  BACKEND_PORT=18000
  FRONTEND_PORT=18501
  DOCHAT_API_CORS_ORIGINS=["http://localhost:18501","http://127.0.0.1:18501"]
  ```

## 3. `curl` Returns Empty Body Against `http://127.0.0.1`

- **Symptom**: `curl http://127.0.0.1:18000/health | python3 -m json.tool` fails with `Expecting value: line 1 column 1`.
- **Root cause**: Shell `HTTP_PROXY` / `HTTPS_PROXY` intercepts loopback requests when `NO_PROXY` omits `127.0.0.1,localhost`.
- **Fix**: Pass `--noproxy '*'` or export `NO_PROXY="127.0.0.1,localhost"`. (`scripts/smoke_test_docker.sh` now passes `--noproxy '*'` automatically.)

## 4. `/ready` Returns `HTTP 503` (`"status": "degraded"`)

- **Expected case**: `checks.database` is `"ok"`, `checks.vector_store` is `"pgvector"`, and only `checks.llm_credentials` is `"missing"` because `GOOGLE_API_KEY` is not configured in production mode. Set a valid `GOOGLE_API_KEY` in `.env` and restart `backend` for `200 ready`.
- **Database case**: If `checks.database` is `"unreachable"`, inspect `docker compose logs postgres migrate backend` and verify `DOCHAT_DB_URL` matches `POSTGRES_*`.

## 5. First PDF Upload Inside Docker Is Slow (~15–20s)

- **Cause**: Lazy initialization downloads `sentence-transformers/all-MiniLM-L6-v2` into `HF_HOME=/tmp/hf_cache` (bounded `512M` `tmpfs`) on the very first upload. Subsequent uploads reuse the cached model in memory.
- **Production note**: Pre-warm or bake the embedding model into a cached image/volume if cold-start upload latency matters.

## 6. `scripts/smoke_test_docker.sh` Fails Variable Interpolation

- **Cause**: Using a custom env file instead of `.env` in the repo root.
- **Fix**: Pass `COMPOSE_ENV_FILE=/path/to/your.env`:
  ```bash
  COMPOSE_ENV_FILE=.env BACKEND_URL=http://127.0.0.1:18000 FRONTEND_URL=http://127.0.0.1:18501 ./scripts/smoke_test_docker.sh
  ```

## 7. `8 skipped` When Running Pytest

- **Cause**: Real PostgreSQL/pgvector/RLS tests (`@pytest.mark.postgres`) skip unless `DOCHAT_TEST_DB_URL` is reachable. Because hardened `docker-compose.yml` does not publish Postgres to the host, bring up the dev override temporarily:
  ```bash
  POSTGRES_PORT=5433 docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d postgres
  DOCHAT_TEST_DB_URL="postgresql+psycopg://dochat:<pw>@127.0.0.1:5433/dochat" pytest
  ```

## 8. macOS Apple Silicon OpenMP Abort (`exit 134`)

- **Cause**: Importing `torch` (via `sentence-transformers`) *after* `faiss` inside a background thread on macOS arm64 triggers a `libomp.dylib` conflict.
- **Mitigation**: Linux Docker containers are unaffected; unit/API tests inject `FakeEmbeddingProvider`.
