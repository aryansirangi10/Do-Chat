# DocChat System Architecture

DocChat is a modular monolith **Agentic RAG Knowledge Intelligence Platform** built around strict separation of concerns, protocol-based seams, and defense-in-depth multi-tenant workspace isolation.

## High-Level System Architecture

```mermaid
flowchart LR
    User["User Browser"] --> FE["Streamlit Frontend\n(frontend/, port 8501)\nUID 10002, read_only"]
    FE -->|"REST + SSE\nBearer JWT"| API["FastAPI Backend\n(backend/app/, port 8000)\nUID 10001, read_only"]

    subgraph Core["Backend Modular Monolith"]
        API --> Auth["Auth & RBAC Layer\nArgon2id + PyJWT + Refresh Rotation"]
        API --> Services["Services\nAuthService · WorkspaceService\nDocumentService · ChatService"]
        Services --> RAG["Stage 2 RAG Pipeline\nValidation · Extraction · Chunking\nHybrid RRF · Reranking · Context Builder"]
        Services --> Agent["Stage 3 LangGraph Workflow\n9-Node Conditional Verification Graph"]
        Services --> Repos["Repository Protocols\nPostgres / In-Memory"]
        Services --> Storage["ObjectStorageProtocol\nLocal Volume (S3-ready seam)"]
    end

    Agent -->|"Untrusted-Data Prompt"| Gemini["Google Gemini 2.5 Flash\n(GOOGLE_API_KEY)"]
    RAG --> PG["PostgreSQL 16 + pgvector\nHNSW · GIN FTS · RLS\n(internal only, port 5432)"]
    Repos --> PG
    Storage --> Vol["Named Volume\ndochat_uploads\n(0600 permissions)"]
```

## Layer Responsibilities

| Layer | Location | Responsibility |
|---|---|---|
| **Frontend UI** | `frontend/` | Modern XSS-safe Streamlit UI consuming FastAPI over HTTP/SSE (`api/` client, `components/`, `views/`, `utils/`). Zero duplicated RAG/DB business logic. |
| **API Routers** | `backend/app/api/v1/` | Thin HTTP endpoints for health, auth, workspaces, documents, chat/SSE streaming, and conversations. |
| **Dependencies** | `backend/app/dependencies/` | Dependency injection (`AppContainer`, `get_auth_context`, `require_permission`, rate-limit guards). |
| **Schemas** | `backend/app/schemas/` | Strict Pydantic v2 request/response contracts and sanitized `ErrorResponse`. |
| **Services** | `backend/app/services/` | Business orchestration across repositories, storage, RAG, and LangGraph (`DocumentService`, `ChatService`, `AuthService`, `WorkspaceService`). |
| **Agent Workflow** | `backend/app/agent/` | Typed 9-node conditional LangGraph workflow with bounded retries, memory summarization, grounding/citation validation, and fallback handling. |
| **RAG Pipeline** | `backend/app/rag/` | PDF validation, Unicode-safe extraction, table/OCR fallbacks, chunking, embeddings, FAISS, BM25, pgvector, PostgreSQL FTS, RRF fusion, reranking, deduplication, and token-budgeted context assembly. |
| **Persistence** | `backend/app/db/`, `repositories/`, `storage/` | SQLAlchemy 2.0 ORM, Alembic migrations, PostgreSQL RLS context management, `VectorStoreProtocol`, and `ObjectStorageProtocol`. |
| **Cross-Cutting Core** | `backend/app/core/` | Environment-driven Pydantic settings, fail-fast production validation, Argon2id/JWT/RBAC security, rate limiting, structured JSON logging with secret redaction, and domain exceptions. |
| **Evaluation** | `evaluation/` | Golden datasets, synthetic sample PDFs, deterministic retrieval/citation/latency metrics, optional LLM-as-a-judge, CLI runners, persisted reports, and dashboard loader. |

## Key Design Patterns

1. **Modular Monolith over Microservices**: Eliminates distributed-transaction and network-hop overhead while keeping module boundaries enforced via Python `Protocol` interfaces (`VectorStoreProtocol`, `DocumentRepositoryProtocol`, `ConversationRepositoryProtocol`, `AuthProviderProtocol`, `ObjectStorageProtocol`).
2. **Replaceable Persistence Seams**: Local development and unit tests can run with in-memory repositories + FAISS; production runs PostgreSQL 16 + `pgvector` + Row-Level Security without changing route handlers or agent logic.
3. **Fail-Closed Defaults**: Missing JWT secrets, unsafe CORS wildcards with credentials, or dev-header flags in `production` raise `ConfigurationError` at startup; unauthenticated requests return `401`.
4. **Verified-Only Streaming**: `/api/v1/chat/stream` streams LangGraph node `progress` events while keeping draft tokens hidden until grounding and citation validation complete.
5. **Legacy Prototype Preservation**: Root-level Stage 1 prototype files (`app.py`, `langgraph_agent.py`, `rag_utils.py`, `vector_store.py`, `style.css`, `requirements.txt`) remain outside Docker build contexts via `.dockerignore`.
