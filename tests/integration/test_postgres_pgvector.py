"""Real PostgreSQL 16 + pgvector integration tests (marked with @pytest.mark.postgres)."""

from __future__ import annotations

import json
import math
import os
import uuid
from collections.abc import Iterator

import pytest
from fastapi import Request
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import make_url

from backend.app.agent.graph import AgentWorkflow
from backend.app.agent.models import ChatMessage, ConversationState
from backend.app.core.config import AgentConfig, APIConfig, DatabaseConfig, RAGConfig
from backend.app.core.exceptions import DatabaseError, VectorStoreError
from backend.app.core.security import AuthContext
from backend.app.db.base import coerce_uuid
from backend.app.db.models import DEFAULT_EMBEDDING_DIMENSION, Conversation, Document, DocumentChunk
from backend.app.db.session import DatabaseManager
from backend.app.dependencies.container import build_default_container
from backend.app.main import create_app
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.hybrid import HybridRetriever
from backend.app.rag.models import ChunkDocument, MetadataFilter
from backend.app.rag.pgvector_store import PgVectorStore
from backend.app.rag.postgres_fts import PostgresFullTextRetriever
from backend.app.repositories.postgres import (
    PostgresConversationRepository,
    PostgresDocumentRepository,
)
from backend.app.repositories.protocols import StoredConversation, StoredDocument
from backend.app.storage.local import LocalFileObjectStorage
from tests.conftest import make_pdf_bytes

TEST_DB_URL = os.getenv(
    "DOCHAT_TEST_DB_URL",
    "postgresql+psycopg://dochat:dochat_dev_password@127.0.0.1:5433/dochat",
)


class _FixedDimFakeEmbedder:
    """Deterministic 384-dim keyword embedding provider matching pgvector column dim."""

    def __init__(self, dim: int = DEFAULT_EMBEDDING_DIMENSION) -> None:
        self._dim = dim
        self._vocab = [
            "security",
            "encryption",
            "oauth",
            "revenue",
            "quarterly",
            "margin",
            "latency",
            "retrieval",
            "vector",
            "policy",
            "retention",
            "compliance",
        ]

    @property
    def model_name(self) -> str:
        return "fake-384-embed"

    def _encode(self, text_value: str) -> list[float]:
        lower = text_value.lower()
        vec = [0.0] * self._dim
        for idx, term in enumerate(self._vocab):
            vec[idx] = float(lower.count(term))
        if sum(vec) == 0.0:
            vec[0] = 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class _WrongDimEmbedder:
    @property
    def model_name(self) -> str:
        return "wrong-dim"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.5, 0.5, 0.5] for _ in texts]

    def embed_query(self, query: str) -> list[float]:
        return [0.5, 0.5, 0.5]


class _ScriptedLLM:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)

    @property
    def model_name(self) -> str:
        return "mock-gemini"

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        return self._replies.pop(0)

    def stream(self, *, system_prompt: str, user_prompt: str) -> Iterator[str]:
        yield self.generate(system_prompt=system_prompt, user_prompt=user_prompt)


@pytest.fixture
def pg_db() -> Iterator[DatabaseManager]:
    cfg = DatabaseConfig(enabled=True, url=TEST_DB_URL, pool_size=2, max_overflow=2)
    manager = DatabaseManager(cfg)
    if not manager.ping():
        manager.dispose()
        pytest.skip(f"PostgreSQL + pgvector test instance unreachable at {TEST_DB_URL}")

    # Clean slate before and after each test without dropping Alembic schema.
    with manager.engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE messages, conversations, document_chunks, documents, users, workspaces CASCADE"))

    try:
        yield manager
    finally:
        with manager.engine.begin() as conn:
            conn.execute(text("TRUNCATE TABLE messages, conversations, document_chunks, documents, users, workspaces CASCADE"))
        manager.dispose()


@pytest.mark.postgres
def test_schema_has_pgvector_extension_and_indexes(pg_db: DatabaseManager) -> None:
    with pg_db.engine.connect() as conn:
        ext = conn.execute(text("SELECT extname FROM pg_extension WHERE extname = 'vector'")).scalar()
        assert ext == "vector"

        indexes = set(
            conn.execute(
                text("SELECT indexname FROM pg_indexes WHERE tablename = 'document_chunks'")
            ).scalars().all()
        )
        assert "ix_chunks_embedding_hnsw" in indexes
        assert "ix_chunks_search_vector" in indexes

        rls_enabled = conn.execute(
            text(
                "SELECT relrowsecurity FROM pg_class "
                "WHERE relname = 'document_chunks'"
            )
        ).scalar()
        assert rls_enabled is True


@pytest.mark.postgres
def test_documents_chunks_conversations_restart_persistence_and_cascade(pg_db: DatabaseManager) -> None:
    doc_repo = PostgresDocumentRepository(pg_db)
    conv_repo = PostgresConversationRepository(pg_db)
    embedder = _FixedDimFakeEmbedder()
    pg_store = PgVectorStore(db_manager=pg_db, embedding_provider=embedder)

    doc = StoredDocument(
        document_id="doc_alpha_1",
        workspace_id="ws_alpha",
        owner_user_id="alice",
        filename="security.pdf",
        sha256="a" * 64,
        size_bytes=4096,
        total_pages=3,
        chunk_count=2,
        tables_extracted=1,
        storage_key="ws_alpha/security.pdf",
    )
    saved_doc = doc_repo.save(doc)
    assert saved_doc.document_id == "doc_alpha_1"
    assert saved_doc.storage_key == "ws_alpha/security.pdf"

    # Duplicate SHA-256 lookup inside same workspace works; absent in ws_beta.
    assert doc_repo.find_by_sha256("a" * 64, workspace_id="ws_alpha") is not None
    assert doc_repo.find_by_sha256("a" * 64, workspace_id="ws_beta") is None

    chunks = [
        ChunkDocument(
            chunk_id="doc_alpha_1:p1:c0",
            doc_id="doc_alpha_1",
            content="OAuth2 security policy requires strict encryption and token validation.",
            source_filename="security.pdf",
            page_number=1,
            chunk_index=0,
            content_type="text",
            workspace_id="ws_alpha",
            metadata={"department": "security"},
        ),
        ChunkDocument(
            chunk_id="doc_alpha_1:p3:t0",
            doc_id="doc_alpha_1",
            content="| Control | Status |\n| --- | --- |\n| ISO-27001 | Active |",
            source_filename="security.pdf",
            page_number=3,
            chunk_index=0,
            content_type="table",
            workspace_id="ws_alpha",
            metadata={"department": "compliance"},
        ),
    ]
    assert pg_store.add_documents(chunks) == 2

    conv = StoredConversation(
        conversation_id="conv_1",
        workspace_id="ws_alpha",
        owner_user_id="alice",
        title="OAuth security check",
        state=ConversationState(
            messages=[
                ChatMessage(role="user", content="What does security.pdf say?"),
                ChatMessage(role="assistant", content="It requires encryption [security.pdf, p. 1]."),
            ],
            summary="Discussed OAuth encryption.",
        ),
    )
    conv_repo.save(conv)

    # Simulate complete server restart with brand-new DatabaseManager + connection pool.
    restarted_db = DatabaseManager(pg_db.config)
    try:
        reloaded_doc_repo = PostgresDocumentRepository(restarted_db)
        reloaded_conv_repo = PostgresConversationRepository(restarted_db)
        reloaded_store = PgVectorStore(db_manager=restarted_db, embedding_provider=embedder)

        assert reloaded_doc_repo.get("doc_alpha_1", workspace_id="ws_alpha") is not None
        assert reloaded_doc_repo.get("doc_alpha_1", workspace_id="ws_beta") is None

        reloaded_conv = reloaded_conv_repo.get("conv_1", workspace_id="ws_alpha")
        assert reloaded_conv is not None
        assert reloaded_conv.state.summary == "Discussed OAuth encryption."
        assert len(reloaded_conv.state.messages) == 2

        hits = reloaded_store.search(
            "OAuth2 encryption",
            top_k=2,
            filters=MetadataFilter(workspace_id="ws_alpha"),
        )
        assert hits
        assert hits[0].chunk.chunk_id == "doc_alpha_1:p1:c0"

        # Cascade delete removes document AND all its chunks/embeddings atomically.
        assert reloaded_doc_repo.delete("doc_alpha_1", workspace_id="ws_beta") is False
        assert reloaded_doc_repo.delete("doc_alpha_1", workspace_id="ws_alpha") is True
        with restarted_db.engine.connect() as conn:
            remaining_chunks = conn.execute(select(DocumentChunk)).scalars().all()
            assert remaining_chunks == []
    finally:
        restarted_db.dispose()


@pytest.mark.postgres
def test_pgvector_hybrid_fts_filtering_isolation_and_dimension_mismatch(pg_db: DatabaseManager) -> None:
    embedder = _FixedDimFakeEmbedder()
    pg_store = PgVectorStore(db_manager=pg_db, embedding_provider=embedder)
    fts = PostgresFullTextRetriever(db_manager=pg_db)
    retriever = HybridRetriever(
        pg_store,
        fts,
        config=RAGConfig(enable_reranking=False, final_top_k=5),
    )

    chunks = [
        ChunkDocument(
            chunk_id="a1:p1:c0",
            doc_id="a1",
            content="Quarterly revenue reached 145 million with strong operating margin growth.",
            source_filename="q2.pdf",
            page_number=1,
            chunk_index=0,
            content_type="text",
            workspace_id="ws_alpha",
            metadata={"department": "finance"},
        ),
        ChunkDocument(
            chunk_id="a1:p2:t0",
            doc_id="a1",
            content="| Code | Meaning |\n| --- | --- |\n| ISO-27001 | Security Standard |",
            source_filename="q2.pdf",
            page_number=2,
            chunk_index=0,
            content_type="table",
            workspace_id="ws_alpha",
            metadata={"department": "security"},
        ),
        ChunkDocument(
            chunk_id="b1:p1:c0",
            doc_id="b1",
            content="Secret beta revenue margin encryption ISO-27001 confidential roadmap.",
            source_filename="beta.pdf",
            page_number=1,
            chunk_index=0,
            content_type="text",
            workspace_id="ws_beta",
            metadata={"department": "finance"},
        ),
    ]
    assert retriever.index_documents(chunks) == 3

    # Cross-workspace isolation enforced in SQL for BOTH pgvector and Postgres FTS.
    alpha_hits = retriever.retrieve(
        "secret beta revenue ISO-27001",
        filters=MetadataFilter(workspace_id="ws_alpha"),
    )
    assert alpha_hits
    assert all(hit.chunk.workspace_id == "ws_alpha" for hit in alpha_hits)
    assert all(hit.chunk.chunk_id != "b1:p1:c0" for hit in alpha_hits)

    # Metadata filtering by content_type + custom JSONB key.
    table_hits = pg_store.search(
        "ISO-27001",
        top_k=5,
        filters=MetadataFilter(
            workspace_id="ws_alpha",
            content_types=frozenset({"table"}),
            custom={"department": "security"},
        ),
    )
    assert [h.chunk.chunk_id for h in table_hits] == ["a1:p2:t0"]

    # Pure PostgreSQL full-text search hits exact identifier.
    fts_hits = fts.search("ISO-27001", top_k=5, filters=MetadataFilter(workspace_id="ws_alpha"))
    assert [h.chunk.chunk_id for h in fts_hits] == ["a1:p2:t0"]

    # Dimension mismatch rejected cleanly.
    bad_store = PgVectorStore(db_manager=pg_db, embedding_provider=_WrongDimEmbedder())
    with pytest.raises(VectorStoreError) as exc_info:
        bad_store.add_documents(chunks[:1])
    assert exc_info.value.code == "EMBEDDING_DIMENSION_MISMATCH"


@pytest.mark.postgres
def test_transaction_rollback_leaves_zero_orphaned_records(pg_db: DatabaseManager) -> None:
    with pytest.raises(DatabaseError), pg_db.session_scope(workspace_id="ws_rollback") as session:
        ws = pg_db.ensure_workspace(session, "ws_rollback")
        # Insert a valid Conversation then trigger duplicate unique constraint error.
        session.add(
            Conversation(
                id=uuid.uuid4(),
                external_id="dup_conv",
                workspace_id=ws.id,
                title="First",
            )
        )
        session.flush()
        session.add(
            Conversation(
                id=uuid.uuid4(),
                external_id="dup_conv",
                workspace_id=ws.id,
                title="Duplicate",
            )
        )
        session.flush()

    with pg_db.engine.connect() as conn:
        assert conn.execute(select(Document)).scalars().all() == []
        assert conn.execute(select(Conversation)).scalars().all() == []


@pytest.mark.postgres
def test_postgres_row_level_security_blocks_cross_tenant_reads(pg_db: DatabaseManager) -> None:
    """Prove PostgreSQL RLS blocks cross-workspace reads even on unfiltered SQL for non-superuser role."""
    embedder = _FixedDimFakeEmbedder()
    pg_store = PgVectorStore(db_manager=pg_db, embedding_provider=embedder)
    pg_store.add_documents(
        [
            ChunkDocument(
                chunk_id="rls_a:p1:c0",
                doc_id="rls_a",
                content="Alpha tenant private security document.",
                source_filename="a.pdf",
                page_number=1,
                chunk_index=0,
                workspace_id="ws_alpha",
            ),
            ChunkDocument(
                chunk_id="rls_b:p1:c0",
                doc_id="rls_b",
                content="Beta tenant private finance document.",
                source_filename="b.pdf",
                page_number=1,
                chunk_index=0,
                workspace_id="ws_beta",
            ),
        ]
    )

    role_name = "dochat_rls_reader"
    with pg_db.engine.begin() as conn:
        conn.execute(text(f"DROP ROLE IF EXISTS {role_name}"))
        conn.execute(text(f"CREATE ROLE {role_name} LOGIN PASSWORD 'rls_test_pw' NOSUPERUSER NOBYPASSRLS"))
        conn.execute(text(f"GRANT USAGE ON SCHEMA public TO {role_name}"))
        conn.execute(text(f"GRANT SELECT ON document_chunks TO {role_name}"))

    rls_url = make_url(TEST_DB_URL).set(username=role_name, password="rls_test_pw")
    rls_engine = create_engine(rls_url)
    try:
        alpha_uuid = str(coerce_uuid("ws_alpha", scope="workspace"))
        with rls_engine.begin() as conn:
            assert conn.execute(text("SELECT current_user")).scalar_one() == role_name
            # Unfiltered SELECT with NO WHERE clause must return 0 rows without workspace GUC.
            assert conn.execute(text("SELECT chunk_key FROM document_chunks")).scalars().all() == []
            # Setting app.current_workspace_id reveals ONLY ws_alpha rows.
            conn.execute(
                text("SELECT set_config('app.current_workspace_id', :ws_id, true)"),
                {"ws_id": alpha_uuid},
            )
            keys = conn.execute(text("SELECT chunk_key FROM document_chunks")).scalars().all()
            assert keys == ["rls_a:p1:c0"]
    finally:
        rls_engine.dispose()
        with pg_db.engine.begin() as conn:
            conn.execute(text(f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {role_name}"))
            conn.execute(text(f"REVOKE USAGE ON SCHEMA public FROM {role_name}"))
            conn.execute(text(f"DROP ROLE IF EXISTS {role_name}"))


@pytest.mark.postgres
def test_fastapi_end_to_end_with_postgres_pgvector(pg_db: DatabaseManager, tmp_path) -> None:
    class _Auth:
        def resolve(self, request: Request) -> AuthContext:
            return AuthContext(
                user_id="pg_user",
                workspace_id="ws_pg_api",
                roles=frozenset({"owner"}),
                is_authenticated=True,
            )

    r_cfg = RAGConfig(enable_ocr_fallback=False, extract_tables=False, enable_reranking=False)
    embedder = _FixedDimFakeEmbedder()
    pg_store = PgVectorStore(db_manager=pg_db, embedding_provider=embedder)
    fts = PostgresFullTextRetriever(db_manager=pg_db)
    retriever = HybridRetriever(pg_store, fts, config=r_cfg)
    llm = _ScriptedLLM([])
    workflow = AgentWorkflow(
        retriever=retriever,
        context_builder=ContextBuilder(r_cfg),
        llm=llm,
        config=AgentConfig(),
    )
    container = build_default_container(
        api_config=APIConfig(environment="development"),
        rag_config=r_cfg,
        db_config=pg_db.config,
        auth_provider=_Auth(),
        database_manager=pg_db,
        object_storage=LocalFileObjectStorage(tmp_path),
        workflow_and_retriever=(workflow, retriever),
    )
    client = TestClient(create_app(container))

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["persistence_mode"] == "postgresql_pgvector"
    assert ready.json()["checks"]["database"] == "ok"

    pdf_bytes = make_pdf_bytes(["Quarterly revenue reached 145 million with strong security compliance."])
    up = client.post(
        "/api/v1/documents/upload",
        files={"file": ("pg_report.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["document_id"]

    llm._replies.extend(
        [
            json.dumps({"intent": "qa", "standalone_query": "quarterly revenue"}),
            json.dumps({"is_sufficient": True, "relevant_chunk_ids": [f"{doc_id}:p1:c0"], "rationale": "ok"}),
            "Quarterly revenue reached 145 million [pg_report.pdf, p. 1].",
            json.dumps({"is_grounded": True, "unsupported_claims": []}),
        ]
    )
    chat = client.post("/api/v1/chat", json={"question": "What was revenue?"})
    assert chat.status_code == 200
    assert chat.json()["citations"][0]["source_filename"] == "pg_report.pdf"

    assert client.delete(f"/api/v1/documents/{doc_id}").status_code == 200
    assert client.get("/api/v1/documents").json()["total"] == 0
