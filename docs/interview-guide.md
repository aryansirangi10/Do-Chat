# DocChat Technical Interview Preparation Guide

Prepared strictly from the **actual implemented DocChat codebase** (`/Users/arya/gitdemo/dochat`). Use this guide to explain architectural trade-offs, security controls, real debugging incidents, and scaling boundaries confidently in Backend, Full-Stack, AI/ML, and DevOps interviews.

---

## A. Project Introductions

### 30-Second Pitch
> "DocChat is an enterprise-oriented Agentic RAG platform I built by evolving a single-file Streamlit PDF chatbot into a modular monolith with FastAPI, PostgreSQL/pgvector, a 9-node conditional LangGraph verification workflow, Argon2id/JWT/RBAC multi-tenancy, a reproducible evaluation suite, and hardened non-root Docker Compose deployment."

### 1-Minute Pitch
> "Simple RAG demos break in production because they lack retrieval precision, hallucination checks, tenant isolation, and durability. I upgraded DocChat into a multi-tenant modular monolith: PDFs go through strict validation, Unicode normalization, table/OCR extraction, and hybrid retrieval combining dense `pgvector` HNSW search with PostgreSQL full-text search via Reciprocal Rank Fusion and optional cross-encoder reranking. A typed 9-node LangGraph workflow rewrites weak queries, checks grounding and page-level citations, and refuses to stream unverified draft tokens. Everything runs behind FastAPI with Argon2id password hashing, short-lived JWTs, refresh-token family rotation, RBAC, PostgreSQL Row-Level Security, and hardened read-only Docker containers — backed by 93 automated tests and honest Stage 8 evaluation reports."

### 3-Minute Technical Walkthrough
1. **Problem & Evolution**: Started as a single-process prototype (Streamlit + FAISS + PyPDF). Identified security gaps, lack of durability, no multi-tenancy, unvalidated citations, and linear prompt chaining.
2. **Ingestion & Retrieval (`backend/app/rag/`)**: Size/magic-byte/encryption/page-limit validation → `pypdf` + `pdfplumber` tables + Tesseract OCR fallback → Unicode NFC cleaning → configurable chunking preserving filename/page/content-type provenance → `VectorStoreProtocol` (FAISS locally, `pgvector` HNSW in prod) + lexical search (BM25 / Postgres FTS) → weighted RRF (`rrf_k=60`) → Jaccard dedup → optional `CrossEncoder` reranker → `tiktoken` budgeter.
3. **Conditional Agent (`backend/app/agent/`)**: Typed `AgentState` across 9 nodes (`analyze_query` → `retrieve` → `grade_relevance` → optional `rewrite_query` → `build_context` → `generate_answer` → `validate_grounding` → `validate_citations` → `final_response`), bounded retries + recursion limit, rolling conversation memory summarization, untrusted-data prompt framing.
4. **Backend, DB & Auth**: FastAPI thin routers + DI container + service/repository protocols → SQLAlchemy 2.0 + Alembic migrations (2 reversible revisions) → 8 tables with HNSW + GIN indexes and RLS (`app.current_workspace_id`) → Argon2id + PyJWT (explicit algorithm allowlist) + SHA-256 refresh-token rotation with reuse detection → 4-role RBAC.
5. **Frontend, Eval & DevOps**: XSS-safe Streamlit client consuming REST + SSE → reproducible `evaluation/` suite (`retrieval_runner`, `rag_runner`, `benchmark_runner`) → multi-stage non-root read-only Dockerfiles, 4-service Compose stack with one-shot `migrate`, Trivy scanning, and SHA-pinned GitHub Actions CI.

---

## B. Backend Architecture Questions

- **Why FastAPI?** Native Pydantic v2 validation, automatic OpenAPI docs, clean `Depends()` DI, async SSE `StreamingResponse`, and strong Python 3.12 typing.
- **Why a modular monolith instead of microservices?** Faster iteration, single ACID transaction boundary across documents/chunks/memberships/tokens, no network hops or distributed sagas. Protocol seams (`VectorStoreProtocol`, `DocumentRepositoryProtocol`, `ObjectStorageProtocol`, `RateLimiterProtocol`) keep future extraction straightforward.
- **How does dependency injection work?** `create_app()` builds an `AppContainer` (`backend/app/dependencies/container.py`). FastAPI dependencies (`get_auth_context`, `require_permission`, `get_document_service`, `get_chat_service`) pull wired services cleanly — tests simply inject fakes.
- **Async vs sync processing?** FastAPI handles I/O boundaries asynchronously (`async def upload_document` streams bounded 64 KB chunks; `chat_stream` runs the synchronous LangGraph iterator in a daemon thread bridged via `asyncio.Queue` + `loop.call_soon_threadsafe` with disconnect cancellation).
- **Why hide draft tokens during SSE streaming?** `/api/v1/chat/stream` streams LangGraph node `progress` events first, then emits `citations` and `answer` **only after** `validate_grounding` and `validate_citations` pass — trading lower TTFT for zero leaked hallucinated or prompt-injected output.
- **Error handling?** Custom `DoChatError` hierarchy maps to HTTP status codes (`400/401/403/404/409/413/429/500`) and returns sanitized `{error_code, message, request_id}` JSON with zero stack traces or SQL leaks.
- **Rate limiting?** Per-IP sliding window (`60 req/60s` API, `10 req/60s` auth, plus `5`-attempt login lockout for `300s`). In-memory today behind a protocol; swap to Redis for multi-worker deployments.

---

## C. RAG & AI Engineering Questions

- **Why RAG instead of fine-tuning?** Dynamic PDFs change frequently, require instant deletion (right to be forgotten), per-tenant isolation, and exact page-level citations — none of which static model weights handle well.
- **Chunking & metadata?** Configurable `recursive` or `semantic` chunking (`chunk_size=1000`, `overlap=200`). Every chunk preserves `source_filename`, `page_number`, `chunk_index`, `content_type` (`text`/`table`/`ocr`), and `workspace_id`.
- **Cosine similarity & normalization?** `PgVectorStore` L2-normalizes embeddings before storage and queries with pgvector's HNSW `vector_cosine_ops` index so inner product / cosine distance aligns cleanly.
- **FAISS vs pgvector?** FAISS is blazing fast in-process for local dev and small benchmarks (`0.036 ms` median on 9 chunks), but lacks ACID transactions, relational joins, FTS, and RLS. `pgvector` keeps vectors + metadata + tenant RLS in one durable database (`1.357 ms` median on 9 chunks).
- **Why hybrid retrieval + RRF?** Dense embeddings catch semantic paraphrases; lexical search (BM25 / Postgres FTS) catches exact IDs, acronyms, and rare terms. RRF (`Σ w_i / (k + rank_i)`) combines rankings without needing fragile score calibration between cosine similarity and BM25/`ts_rank`.
- **Why reranking?** Bi-encoders compress query and chunk separately. An optional `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`) attends across query+chunk pairs jointly for higher top-K precision, applied *after* cheap first-stage recall to keep latency bounded.
- **Preventing hallucinations & prompt injection?** (1) Strict untrusted-data framing in `prompts.py`, (2) grounding validation checking claims against retrieved context, (3) citation validation verifying filename + page appear in retrieved chunks, (4) bounded regeneration and safe fallback.
- **Why LangGraph over a simple LCEL chain?** Linear chains cannot loop conditionally on low retrieval relevance, rewrite queries, or reject/regenerate ungrounded answers with a hard `recursion_limit` preventing infinite loops.
- **Conversation memory?** Rolling buffer (`memory_max_messages=8`, `memory_keep_recent=4`) summarizes older turns and avoids blindly stuffing unrelated chat history into retrieval queries.

---

## D. Database Engineering Questions

- **Schema highlights?** 8 UUID-keyed tables (`workspaces`, `users`, `workspace_memberships`, `refresh_tokens`, `documents`, `document_chunks`, `conversations`, `messages`) with `ON DELETE CASCADE` on tenant/document/conversation children and `SET NULL` on optional `owner_user_id`.
- **HNSW vs IVFFlat?** HNSW (`m=16`, `ef_construction=64`) requires no training step and offers strong recall/latency immediately on growing tables; trade-off is higher RAM and index build cost.
- **GIN index & FTS?** `search_vector` is a persisted generated `TSVECTOR` column (`to_tsvector('english', coalesce(content, ''))`) indexed with GIN so writes stay consistent automatically.
- **Row-Level Security (RLS)?** `DatabaseManager.session_scope()` runs `SELECT set_config('app.current_workspace_id', :ws_id, true)` (transaction-local!). In production, the app **must** connect as a `NOSUPERUSER NOBYPASSRLS` role — superusers bypass RLS.
- **Document deletion consistency?** `DocumentService.delete_document()` deletes chunks via the retriever, deletes the `Document` row (cascading any remaining chunks), and removes the PDF object from `ObjectStorageProtocol`.
- **Why keep raw PDFs out of PostgreSQL?** Avoids bloating DB dumps, WAL volume, and shared buffers. Storing only `storage_key` keeps `ObjectStorageProtocol` S3/GCS-ready.

---

## E. Authentication, Security & Multi-Tenancy

- **Why Argon2id?** Memory-hard, GPU/ASIC-resistant password hashing recommended by OWASP, implemented via `argon2-cffi`.
- **JWT + Refresh Token Rotation?** Short-lived access tokens (`15m`, `HS256` with explicit algorithm allowlist, checking `sub`, `iss`, `aud`, `iat`, `exp`, `jti`). Refresh tokens are CSPRNG strings stored **only as SHA-256 digests**. Rotating marks the old row `replaced_by_id`; reusing an already-rotated token triggers **family revocation** (`family_id`) to contain stolen tokens.
- **RBAC?** 4 roles (`owner`, `admin`, `member`, `viewer`) mapped to 10 granular permissions. Server derives caller from verified JWT and checks `workspace_memberships` — never trusts a client-supplied workspace header in production. `can_manage_role_assignment()` blocks privilege escalation by admins.
- **Production fail-closed config?** `validate_production_settings()` crashes startup on weak/placeholder JWT secrets (`<32` chars), `allow_dev_workspace_header=true`, wildcard CORS with credentials, or disabled DB under strict startup.
- **Container hardening?** Multi-stage `python:3.12-slim`, non-root UIDs (`10001`/`10002`), `read_only: true` root filesystems, bounded `tmpfs`, `cap_drop: [ALL]`, `no-new-privileges:true`, loopback-only host ports, internal-only Postgres network, unused base-image `/usr/local` `pip`/`ensurepip` stripped.

---

## F. DevOps & Cloud Questions

- **Why multi-stage Docker builds?** Keeps build tools out of runtime images, separates `/opt/venv` construction from minimal runtime, and enables independent backend/frontend sizing (`backend` has OCR + CPU PyTorch; `frontend` stays lightweight at `191 MB` compressed).
- **One-shot `migrate` service?** Prevents race conditions when multiple backend replicas boot simultaneously.
- **ARM64 vs AMD64?** Developed natively on Apple Silicon (`arm64`), cross-built `frontend` for `linux/amd64` (`195 MB`), and configured `ci.yml` to publish multi-arch (`linux/amd64,linux/arm64`) manifests to GHCR on `main`/tags.
- **Kubernetes readiness?** Swap local `dochat_uploads` volume → S3/GCS, swap in-memory rate limiter/lockout → Redis, use managed Postgres + PgBouncer, external Secrets Manager / CSI driver, and split `/health` (liveness) vs `/ready` (readiness).

---

## G. Testing & Evaluation Questions

- **Testing pyramid?** 93 pytest tests spanning unit tests (RAG components, auth security, metrics, frontend client/XSS safety, production config) and integration tests (LangGraph workflow, FastAPI REST/SSE, RBAC, and 8 real PostgreSQL 16 + `pgvector` + RLS tests).
- **Metric definitions?**
  - **Precision@K**: fraction of top-K results that are relevant.
  - **Recall@K**: fraction of all relevant items retrieved in top-K.
  - **MRR**: mean of `1 / rank_of_first_relevant_item`.
  - **NDCG@K**: graded ranking discount (`DCG@K / IDCG@K`).
  - **Citation Precision/Recall/F1**: whether claimed `(source, page)` citations match real context evidence.
  - **P95 latency**: 95th-percentile latency across repeated warmup-adjusted iterations.
- **Why honest synthetic labeling matters?** Stage 8 uses `synthetic_golden_v1.0` with `deterministic_hash_384` embeddings and oracle mode — proving pipeline/metric correctness in free CI without fabricating real-world Gemini quality numbers.

---

## H. Five Real Engineering Incidents (Actual Events from This Build)

### 1. Authenticated User UUID Mismatch on PDF Upload (`Stage 9.1`)
- **Symptom**: First live Docker `POST /api/v1/documents/upload` returned `500 DATABASE_ERROR` (`IntegrityError`) right after `pgvector` reported `Upserted chunks: 1`.
- **Root cause**: `DatabaseManager.ensure_user()` looked up users via `coerce_uuid(f"{workspace_key}:{user_key}")`, while Stage 6 JWT registration stored `users.id == uuid.UUID(user_key)`. Lookup missed and attempted a duplicate insert violating `uq_users_workspace_external_key`.
- **Investigation**: Queried `users` and `documents` in `dochat-postgres`, compared UUID columns side-by-side.
- **Fix**: Updated `ensure_user()` to check direct `uuid.UUID(user_key)` first, then `(workspace_id, external_key)`, before creating a placeholder row.
- **Verification**: Rebuilt backend image; upload returned `201 Created` and passed restart persistence.
- **Lesson**: Always run full-stack end-to-end tests combining Stage 6 JWT users with Stage 5 PostgreSQL repositories (mocked tests hid the UUID contract mismatch).

### 2. Incomplete Document Metadata Update on Stub Row (`Stage 9.1`)
- **Symptom**: Inspection of the `documents` table showed `storage_key` was `NULL` after `PgVectorStore.add_documents()` pre-created a stub row before `PostgresDocumentRepository.save()`.
- **Root cause**: The `else:` update branch in `PostgresDocumentRepository.save()` omitted `owner_user_id`, `storage_key`, `sha256`, `size_bytes`, and `total_pages`.
- **Fix**: Added those field assignments in `backend/app/repositories/postgres.py`.
- **Verification**: Live upload confirmed `has_storage_key=t`, `has_owner=t`, and `DELETE` removed both the DB row and the `dochat_uploads` file.
- **Lesson**: Idempotent pre-creation paths must explicitly reconcile every authoritative field on final commit.

### 3. Docker BuildKit TLS Error vs `dockerd` (`Stage 9` / `9.1`)
- **Symptom**: `docker build` / `docker buildx build --platform linux/amd64` failed with `x509: "auth.docker.io" certificate is not trusted`.
- **Root cause**: BuildKit (`v0.30.0`) failed TLS verification on uncached remote manifests while host `curl`, `openssl s_client`, and `dockerd` (`docker pull`) all succeeded with `Verify return code: 0`. Clocks matched (`2026-12-22`).
- **Fix**: Pre-pulled verified official images via `docker pull` (zero TLS bypass, no insecure registries).
- **Verification**: Both ARM64 images and AMD64 frontend built cleanly.
- **Lesson**: Separate transport/resolver layers (`curl` vs `dockerd` vs BuildKit) systematically before assuming host CA corruption.

### 4. PostgreSQL FTS Retrieval Weakness (`Stage 8`)
- **Symptom**: Real Stage 8 evaluation revealed `postgres_fts` scored `0.2000` MRR alone versus `0.9500` for `bm25` and `0.9000` for `dense_pgvector`.
- **Root cause**: `websearch_to_tsquery` implicitly **ANDs** every token in a natural-language question, dropping documents missing even one phrasing word.
- **Mitigation**: Hybrid RRF fusion (`hybrid_rrf_pgvector_fts`) recovered `0.9500` MRR; future improvement is OR/disjunctive `tsquery` generation or a BM25 extension (`pg_bm25`).
- **Lesson**: Never assume Postgres FTS is mathematically equivalent to Okapi BM25 — measure both on the exact same dataset.

### 5. Container Upload Persistence Verification (`Stage 9.1`)
- **Symptom**: Need proof that uploaded PDFs, `pgvector` vectors, and relational metadata survive container restarts under `read_only: true` + non-root UID `10001`.
- **Investigation**: Verified volume mount ownership, `HF_HOME=/tmp/hf_cache` write access on bounded `tmpfs`, inode `25857` on `/app/data/uploads`, and `vector_dims(embedding) = 384`.
- **Verification**: Ran `docker compose restart backend` → healthy in ~8s → `GET /api/v1/documents`, `GET /api/v1/documents/{id}`, file inode, and `pgvector` chunk row all remained intact; `DELETE` removed both file and DB rows.
- **Lesson**: Hardened `read_only` containers must be tested with real write paths (model download cache + file upload + restart), not just `/health`.

---

## I. Difficult Interviewer Follow-Ups (Scale & Production Reality)

| Question | Grounded Answer |
|---|---|
| **What happens at 100,000 documents (~1M+ chunks)?** | In-memory `BM25Retriever` and local disk uploads break first. In PostgreSQL + `pgvector`, tune HNSW (`m`, `ef_construction`, `ef_search`), move to partitioned tables or dedicated vector cluster, batch embeddings asynchronously via a worker queue (Celery/Arq/SQS), and move raw PDFs to S3/GCS. |
| **What breaks immediately with 2+ backend replicas?** | (1) `InMemoryRateLimiter` and `LoginAttemptTracker` stop sharing state → swap to Redis. (2) `LocalFileObjectStorage` splits uploads per node → swap to S3/GCS. (3) Local model cache downloads per pod → bake or mount shared cache. (4) `HS256` works across identical replicas, though `RS256`/`EdDSA` is preferred across services. |
| **How do you monitor it in production?** | Ship JSON logs (`request_id`, `status_code`, `latency_ms`) to CloudWatch/Datadog, add OpenTelemetry tracing + Prometheus metrics (upload duration, retrieval recall/latency, LLM error rate, fallback rate, 429/401 spikes), and alert on `/ready` `503`s and DB pool exhaustion. |
| **How do you troubleshoot wrong answers?** | Check `include_trace` / LangGraph node logs: (1) Was the chunk retrieved? If not, check `metadata_json`, RLS `workspace_id`, FTS query terms, or chunking overlap. (2) Was it filtered by `grade_relevance`? (3) Did `validate_grounding` or `validate_citations` trigger fallback? (4) Confirm against a curated golden QA item before tuning thresholds. |
| **What is the weakest part of the project today?** | No live Gemini evaluation scores yet (`GOOGLE_API_KEY` unset), small synthetic corpus (3 PDFs), Streamlit `st.session_state` token storage (not `HttpOnly` cookies), unfixed Debian `13.8` `libxml2` CVE, and `backend` AMD64 build not yet run on a native AMD64 CI runner. |
