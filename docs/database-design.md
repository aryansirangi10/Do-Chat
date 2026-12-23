# Database Design & Migrations

DocChat uses **PostgreSQL 16 + `pgvector`** managed through **SQLAlchemy 2.0** ORM (`backend/app/db/models.py`) and **Alembic** migrations (`backend/app/db/migrations/`).

## Entity-Relationship Diagram

```mermaid
erDiagram
    WORKSPACES ||--o{ USERS : "home workspace"
    WORKSPACES ||--o{ WORKSPACE_MEMBERSHIPS : "grants access"
    USERS ||--o{ WORKSPACE_MEMBERSHIPS : "belongs to"
    USERS ||--o{ REFRESH_TOKENS : "holds"
    WORKSPACES ||--o{ REFRESH_TOKENS : "active scope"
    WORKSPACES ||--o{ DOCUMENTS : "owns"
    USERS ||--o{ DOCUMENTS : "uploaded_by (SET NULL)"
    DOCUMENTS ||--o{ DOCUMENT_CHUNKS : "contains (CASCADE)"
    WORKSPACES ||--o{ DOCUMENT_CHUNKS : "tenant scope"
    WORKSPACES ||--o{ CONVERSATIONS : "owns"
    USERS ||--o{ CONVERSATIONS : "owner (SET NULL)"
    CONVERSATIONS ||--o{ MESSAGES : "contains (CASCADE)"
    WORKSPACES ||--o{ MESSAGES : "tenant scope"

    WORKSPACES {
        uuid id PK
        string external_key UK
        string name
    }
    USERS {
        uuid id PK
        uuid workspace_id FK
        string external_key
        string email UK
        string display_name
        string password_hash
        string role
        bool is_active
        timestamptz last_login_at
    }
    WORKSPACE_MEMBERSHIPS {
        uuid id PK
        uuid workspace_id FK
        uuid user_id FK
        string role "owner|admin|member|viewer"
    }
    REFRESH_TOKENS {
        uuid id PK
        uuid user_id FK
        uuid workspace_id FK
        string token_hash UK "SHA-256 hex"
        uuid family_id
        uuid replaced_by_id FK
        timestamptz expires_at
        timestamptz revoked_at
        string revoked_reason
    }
    DOCUMENTS {
        uuid id PK
        string external_id
        uuid workspace_id FK
        uuid owner_user_id FK
        string original_filename
        string storage_key
        string sha256
        bigint size_bytes
        int total_pages
        int chunk_count
        int tables_extracted
        bool ocr_used
        string processing_status "pending|processing|ready|failed"
        jsonb warnings_json
    }
    DOCUMENT_CHUNKS {
        uuid id PK
        string chunk_key
        uuid document_id FK
        uuid workspace_id FK
        string source_filename
        int page_number
        int chunk_index
        string content_type "text|table|ocr"
        text content
        string content_hash
        jsonb metadata_json
        vector_384 embedding "HNSW cosine"
        tsvector search_vector "GIN persisted computed"
    }
    CONVERSATIONS {
        uuid id PK
        string external_id
        uuid workspace_id FK
        uuid owner_user_id FK
        string title
        text summary
    }
    MESSAGES {
        uuid id PK
        uuid conversation_id FK
        uuid workspace_id FK
        string role "user|assistant"
        text content
        int sequence_no
    }
```

## Indexes & Constraints

- **Vector ANN index**: `ix_chunks_embedding_hnsw` using `hnsw (embedding vector_cosine_ops)` with `m = 16`, `ef_construction = 64`.
- **Full-text search index**: `ix_chunks_search_vector` using `gin` on the persisted generated column `to_tsvector('english', coalesce(content, ''))`.
- **Deduplication constraints**: `uq_documents_workspace_sha256` prevents duplicate PDFs inside the same workspace while allowing identical PDFs across separate tenants; `uq_chunks_workspace_chunk_key` guarantees idempotent chunk upserts.
- **Role & status checks**: `ck_memberships_role`, `ck_documents_processing_status`, `ck_chunks_page_positive`, `ck_chunks_content_type`, `ck_messages_role`.
- **Binary storage separation**: Raw PDF bytes are **never** stored in PostgreSQL; only `storage_key` references `ObjectStorageProtocol` (`LocalFileObjectStorage` on `dochat_uploads` volume today, S3/GCS seam for production).

## Transaction & Multi-Tenancy Strategy

1. **`DatabaseManager.session_scope(workspace_id=..., user_id=...)`** (`backend/app/db/session.py`):
   - Sets transaction-local PostgreSQL GUCs via `SELECT set_config('app.current_workspace_id', :ws_id, true)` and `app.current_user_id`.
   - Commits on success; rolls back and converts `SQLAlchemyError` to sanitized `DatabaseError` on failure.
2. **PostgreSQL Row-Level Security (RLS)**:
   - Defense-in-depth policies restrict rows by `app.current_workspace_id`.
   - **Critical production requirement**: Run the application with a dedicated `NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE` database role — superusers bypass RLS automatically.
3. **Document Deletion Consistency**:
   - `DocumentService.delete_document()` removes chunks via retriever, deletes the `Document` row (cascade safety on `document_chunks`), and removes the file from `ObjectStorageProtocol`.
4. **Stage 9.1 Real Bug Fixes**:
   - `ensure_user()` now checks `uuid.UUID(user_key)` first and then `(workspace_id, external_key)` before inserting a placeholder row, fixing the `IntegrityError` triggered by Stage 6 JWT users.
   - `PostgresDocumentRepository.save()` now updates `owner_user_id`, `storage_key`, `sha256`, `size_bytes`, and `total_pages` when finalizing a stub `Document` row pre-created by `PgVectorStore.add_documents()`.

## Alembic Migrations

Two reversible migrations exist under `backend/app/db/migrations/`:
- `20261222_0001`: Enables `pgvector` extension, creates core 6 tables, GIN + HNSW indexes, and RLS policies.
- `20261222_0002`: Adds `workspace_memberships`, `refresh_tokens`, `users.display_name`, `users.last_login_at`, and RLS on `workspace_memberships`.

```bash
alembic upgrade head       # apply all migrations
alembic downgrade -1       # roll back one revision
alembic upgrade head       # re-apply cleanly
```

In Docker Compose, migrations execute in a dedicated one-shot `migrate` service **before** `backend` starts — never inside every application replica.
