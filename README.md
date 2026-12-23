# DocChat — Enterprise Agentic RAG Knowledge Intelligence Platform

DocChat is a production-oriented, multi-tenant **Agentic Retrieval-Augmented Generation (RAG)** platform built with **FastAPI**, **LangGraph**, **PostgreSQL 16 + `pgvector`**, **Google Gemini 2.5 Flash**, **Streamlit**, and hardened **Docker Compose** deployment.

> **Project Status:** Stages 1–10 implemented and locally verified inside `/Users/arya/gitdemo/dochat`. No live cloud deployment has been executed; live Gemini LLM evaluation metrics are explicitly marked **Not measured** because `GOOGLE_API_KEY` is unset locally.

---

## Key Differentiators

- **Modular monolith architecture** with clean Python `Protocol` seams (`VectorStoreProtocol`, `DocumentRepositoryProtocol`, `ConversationRepositoryProtocol`, `AuthProviderProtocol`, `ObjectStorageProtocol`, `RateLimiterProtocol`).
- **Advanced hybrid RAG pipeline**: PDF validation, Unicode-safe extraction, table/OCR fallbacks, configurable chunking, dense retrieval (`FAISS` / `pgvector` HNSW), lexical search (`BM25` / PostgreSQL GIN FTS), weighted Reciprocal Rank Fusion (RRF), Jaccard deduplication, optional cross-encoder reranking, and `tiktoken` budget assembly.
- **Typed 9-node conditional LangGraph workflow**: query analysis, retrieval, relevance grading, bounded query rewriting, context construction, generation, grounding validation, citation verification, and safe fallback — with zero unverified draft tokens leaked over SSE.
- **Multi-tenant security & RBAC**: Argon2id password hashing, short-lived PyJWT access tokens, SHA-256 hashed refresh-token rotation with reuse-triggered family revocation, 4-role RBAC (`owner`, `admin`, `member`, `viewer`), and PostgreSQL Row-Level Security (RLS).
- **Reproducible evaluation suite**: documented golden synthetic dataset, deterministic retrieval/citation/latency metrics, persisted JSON/CSV/Markdown reports, and a live Streamlit Evaluation dashboard.
- **Hardened containerization**: multi-stage `python:3.12-slim` images, non-root UIDs (`10001`/`10002`), `read_only: true` root filesystems, dropped Linux capabilities, internal-only PostgreSQL network, and one-shot Alembic migration service.

---

## Architecture Overview

```mermaid
flowchart LR
    User["User Browser"] --> FE["Streamlit Frontend\nport 8501 · UID 10002 · read_only"]
    FE -->|"REST + SSE\nBearer JWT"| API["FastAPI Backend\nport 8000 · UID 10001 · read_only"]
    API --> RAG["Stage 2 RAG Pipeline\nHybrid RRF + Rerank + Citations"]
    API --> Agent["Stage 3 LangGraph\n9-Node Verification Workflow"]
    Agent --> Gemini["Google Gemini 2.5 Flash"]
    API --> DB["PostgreSQL 16 + pgvector\nHNSW · GIN FTS · RLS (internal)"]
    API --> Vol["Named Volume\ndochat_uploads (0600)"]
```

See detailed diagrams in [`docs/architecture.md`](docs/architecture.md), [`docs/rag-pipeline.md`](docs/rag-pipeline.md), [`docs/database-design.md`](docs/database-design.md), and [`docs/authentication-security.md`](docs/authentication-security.md).

---

## Technology Stack

| Layer | Technologies | Why Used |
|---|---|---|
| **Backend** | Python `3.12`, FastAPI, Pydantic v2, Uvicorn | Typed validation, OpenAPI generation, clean DI, async SSE streaming |
| **AI / Agent** | LangGraph, LangChain Core, Google Gemini 2.5 Flash | Stateful conditional routing, bounded retries, grounding/citation checks |
| **Retrieval** | HuggingFace `sentence-transformers` (`all-MiniLM-L6-v2`), `cross-encoder/ms-marco-MiniLM-L-6-v2`, `FAISS`, `rank-bm25`, `tiktoken`, `pypdf`, `pdfplumber`, `tesseract-ocr` | Lazy-loaded embeddings, hybrid lexical/dense recall, token-budgeted context, table & OCR fallbacks |
| **Database** | PostgreSQL 16, `pgvector` (HNSW), GIN `TSVECTOR`, SQLAlchemy 2.0, `psycopg` v3, Alembic | ACID multi-tenant storage, SQL vector search, reversible migrations, RLS |
| **Frontend** | Streamlit, `httpx` | Rapid, clean, XSS-safe UI consuming FastAPI REST + SSE directly |
| **Security** | `argon2-cffi` (Argon2id), PyJWT, RBAC, CORS, security headers, sliding-window rate limits | Memory-hard password hashing, revocable token families, fail-closed prod checks |
| **DevOps** | Docker multi-stage builds, Docker Compose v2, GitHub Actions (SHA-pinned), GHCR, Trivy | Reproducible non-root containers, automated validation, transparent vulnerability scanning |
| **Testing & Eval** | `pytest`, `pytest-cov`, `ruff`, custom `evaluation/` suite | 93 automated tests (incl. 8 real PostgreSQL/pgvector/RLS tests) & reproducible reports |

---

## Implemented Features

- **Document Management**: Bounded PDF upload (magic bytes, size, page cap, encryption check, filename sanitization, SHA-256 deduplication per workspace), listing, metadata inspection, and cascading deletion (chunks + DB row + stored PDF).
- **Grounded Chat & Analysis**: Single/multi-turn QA with rolling conversation memory, multi-PDF comparison, multi-document summarization, and verified-only SSE streaming (`progress` → `citations` → `answer` → `done`).
- **Authentication & Workspaces**: Registration, login, refresh-token rotation + reuse detection, logout, `/api/v1/auth/me`, workspace creation, and RBAC member management.
- **Evaluation Dashboard**: Live Streamlit dashboard rendering persisted Stage 8 JSON reports (`evaluation/reports/`).

---

## Live Application Screenshots

All screenshots below were captured directly from the running Dockerized Streamlit frontend (`http://127.0.0.1:18501`) and FastAPI backend (`http://127.0.0.1:18000/docs`).

### Document Library (Live PDF Upload & `pgvector` Indexing)
![DocChat Document Library showing rag_architecture.pdf indexed](docs/screenshots/01-documents-library.png)

### Chat Workspace (Grounded Chat, Compare PDFs & Summarize)
![DocChat Chat Workspace with document filter and citations panel](docs/screenshots/02-chat-workspace.png)

### Evaluation Dashboard (Persisted Stage 8 Reports)
![DocChat Evaluation Dashboard displaying Stage 8 retrieval and citation reports](docs/screenshots/03-evaluation-dashboard.png)

### FastAPI Backend OpenAPI Docs (Swagger UI `0.8.0`)
![DocChat FastAPI Swagger UI showing health and auth endpoints](docs/screenshots/04-fastapi-swagger.png)

---

## Quick Start

### Option A: Docker Compose (Recommended)

**Prerequisites:** Docker Engine / Docker Desktop with Compose v2, ≥ 4 GB RAM.

```bash
cd /Users/arya/gitdemo/dochat
cp .env.example .env
# Edit .env and set strong values for:
#   POSTGRES_PASSWORD
#   DOCHAT_AUTH_JWT_SECRET_KEY (>= 32 chars, e.g. python3 -c "import secrets; print(secrets.token_urlsafe(48))")
#   GOOGLE_API_KEY (required for live Gemini answers & /ready HTTP 200)

docker compose up --build -d
docker compose ps
```

Default loopback-only URLs (override `BACKEND_PORT` / `FRONTEND_PORT` in `.env` if occupied):
- **Frontend UI**: `http://127.0.0.1:8501`
- **Backend OpenAPI**: `http://127.0.0.1:8000/docs`
- **Health / Readiness**: `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/ready`
- **PostgreSQL**: internal network only (`postgres:5432`). Use `docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d` to expose `127.0.0.1:${POSTGRES_PORT:-5433}` locally.

Smoke test & safe shutdown:
```bash
COMPOSE_ENV_FILE=.env ./scripts/smoke_test_docker.sh
docker compose restart backend
docker compose down          # preserves dochat_pgdata and dochat_uploads volumes
```

### Option B: Local Python 3.12 Virtual Environment

```bash
cd /Users/arya/gitdemo/dochat
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ocr]"

# Run checks & tests (set DOCHAT_TEST_DB_URL to include real Postgres/pgvector/RLS tests)
ruff check backend frontend evaluation tests
pytest --cov=backend.app --cov=frontend --cov=evaluation --cov-report=term-missing
```

---

## API Documentation

Full endpoint reference and `curl` examples: [`docs/api-reference.md`](docs/api-reference.md). Interactive Swagger UI is served at `/docs` and ReDoc at `/redoc`.

Key route groups: `/health`, `/ready`, `/api/v1/auth/*`, `/api/v1/workspaces/*`, `/api/v1/documents/*`, `/api/v1/chat/*`, `/api/v1/conversations/*`.

---

## Evaluation Results (Stage 8 — Actual Measured Outputs)

> **Corpus disclosure:** Measured on a **small synthetic corpus** (`synthetic_golden_v1.0`, 3 PDFs, 9 chunks, 10 retrieval queries, 12 QA items) with **deterministic 384-dim hash embeddings** (`deterministic_hash_384`) and a **lexical reranker**. **Live Google Gemini generation & LLM-as-a-judge are NOT measured** (`GOOGLE_API_KEY` unset).

| Strategy (`retrieval_45874914`) | MRR | P@1 | R@5 | NDCG@5 | Median (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `dense_faiss` | 0.9000 | 0.8000 | 1.0000 | 0.9177 | 0.04 | 2.44 |
| `bm25` | 0.9500 | 0.9000 | 1.0000 | 0.9546 | 0.04 | 0.07 |
| `hybrid_rrf_faiss_bm25` | 0.9500 | 0.9000 | 1.0000 | 0.9546 | 0.20 | 0.29 |
| `hybrid_rrf_faiss_bm25_rerank` | 0.9500 | 0.9000 | 1.0000 | 0.9546 | 0.28 | 0.30 |
| `dense_pgvector` | 0.9000 | 0.8000 | 1.0000 | 0.9177 | 1.43 | 2.71 |
| `postgres_fts` | 0.2000 | 0.2000 | 0.2000 | 0.2000 | 1.12 | 1.85 |
| `hybrid_rrf_pgvector_fts` | 0.9500 | 0.9000 | 1.0000 | 0.9546 | 2.60 | 3.59 |

RAG/citation oracle run (`rag_5d6eac57`): lexical faithfulness proxy `0.8667`, answer relevancy proxy `0.4687`, context relevancy proxy `0.4356`, fact completeness `0.9667`, citation F1 `1.0`, LLM Judge **Not measured**. Full metrics and latency benchmarks: [`docs/evaluation.md`](docs/evaluation.md).

---

## Security & Container Vulnerability Status (Trivy, Unfiltered)

Stage 10 stripped unused base-image `/usr/local` `pip`/`ensurepip` wheels from both runtime images, eliminating all **5 `pip==25.0.1` `MEDIUM` CVEs** (`8 → 3` Python CVEs per image):

| Image | Target | CRITICAL | HIGH | MEDIUM | Fixable | Unfixed |
|---|---|---:|---:|---:|---:|---:|
| `dochat-frontend:stage10` | Debian `13.8` (`os-pkgs`) | `0` | `53` | `71` | `0` | `124` |
| `dochat-frontend:stage10` | Python (`python-pkg`) | `0` | `1` | `2` | `2`* | `1` |
| `dochat-backend:stage10` | Debian `13.8` (`os-pkgs`) | `1` | `99` | `226` | `0` | `326` |
| `dochat-backend:stage10` | Python (`python-pkg`) | `0` | `1` | `2` | `2`* | `1` |

- **1 `CRITICAL` (backend OS, unfixed)**: `CVE-2026-6653` in `libxml2` (Debian `13.8` trixie; no upstream patch yet).
- **1 `MEDIUM` (both images, unfixed)**: `CVE-2026-137940` in `pillow==13.0.0` (`/opt/venv`).
- **\*`setuptools==70.3.0` (1 `HIGH`, 1 `MEDIUM`)**: Trivy reports `PkgPath=None` (not present on disk under `/opt/venv` or `/usr/local` in `dochat-frontend:stage10`; metadata artifact from base image).

See full security design: [`docs/authentication-security.md`](docs/authentication-security.md).

---

## Documentation Index

| Document | Contents |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | System diagram, layer responsibilities, design patterns |
| [`docs/rag-pipeline.md`](docs/rag-pipeline.md) | Hybrid retrieval, BM25 vs Postgres FTS, 9-node LangGraph |
| [`docs/database-design.md`](docs/database-design.md) | ER diagram, HNSW/GIN indexes, RLS, Alembic migrations |
| [`docs/authentication-security.md`](docs/authentication-security.md) | Argon2id, JWT rotation, RBAC matrix, known limits |
| [`docs/api-reference.md`](docs/api-reference.md) | REST/SSE endpoint table, error format, `curl` examples |
| [`docs/evaluation.md`](docs/evaluation.md) | Stage 8 measured metrics, corpus disclosures, reproduction |
| [`docs/deployment.md`](docs/deployment.md) | Local Compose, cloud architecture options, prod checklist |
| [`docs/troubleshooting.md`](docs/troubleshooting.md) | BuildKit TLS, proxy loopback, ports, OCR/OpenMP fixes |
| [`docs/technical-decisions.md`](docs/technical-decisions.md) | Key architectural decisions and trade-offs |
| [`docs/interview-guide.md`](docs/interview-guide.md) | Pitches, Q&A across 4 tracks, 5 real incidents, scale-up follow-ups |

---

## Known Limitations & Next Improvements

1. **Live Gemini evaluation not yet executed** (`GOOGLE_API_KEY` unset locally); run `.github/workflows/eval-live-llm.yml` on a real corpus when funded.
2. **Small synthetic evaluation corpus** (3 PDFs / 9 chunks); expand to 100s–10,000s of real documents before tuning HNSW or claiming retrieval superiority.
3. **`dochat-backend` AMD64 image not yet built locally** (ARM64 backend + both ARM64 and AMD64 frontend images verified); run GitHub Actions CI on a native AMD64 runner.
4. **Horizontal scaling prerequisites**: replace `InMemoryRateLimiter`/`LoginAttemptTracker` with Redis, `LocalFileObjectStorage` with S3/GCS, and consider asymmetric `RS256`/`EdDSA` JWT signing with `kid` rotation.
5. **Streamlit token storage**: `st.session_state` is not equivalent to hardened `HttpOnly; Secure; SameSite` browser cookies with CSRF protection.
6. **PostgreSQL FTS semantics**: `websearch_to_tsquery` ANDs query terms (standalone MRR `0.2000`); improve with disjunctive OR weighting or `pg_bm25`.
7. **Container base OS CVEs**: Monitor Debian `13.8` patches for `libxml2` (`CVE-2026-6653`) and upstream `pillow` updates.
8. **Legacy root prototype files**: `app.py`, `langgraph_agent.py`, `rag_utils.py`, `vector_store.py`, `style.css`, and `requirements.txt` remain at the root for reference and are excluded from container builds via `.dockerignore`.
