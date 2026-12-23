"""PostgreSQL + pgvector implementation of VectorStoreProtocol (zero full-index RAM loading)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from backend.app.core.exceptions import VectorStoreError
from backend.app.core.logging import get_logger
from backend.app.db.base import coerce_uuid
from backend.app.db.models import Document, DocumentChunk
from backend.app.db.session import DatabaseManager
from backend.app.rag.embeddings import EmbeddingProvider
from backend.app.rag.models import ChunkDocument, MetadataFilter, RetrievedChunk

logger = get_logger(__name__)


def _normalize_vector(values: list[float], expected_dim: int) -> list[float]:
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != expected_dim:
        raise VectorStoreError(
            f"Embedding dimension mismatch: expected {expected_dim}, got {arr.shape}.",
            public_message="Embedding dimensions do not match the configured vector index.",
            code="EMBEDDING_DIMENSION_MISMATCH",
        )
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr.tolist()


def _row_to_chunk(row: DocumentChunk, workspace_key: str) -> ChunkDocument:
    return ChunkDocument(
        chunk_id=row.chunk_key,
        doc_id=str(row.metadata_json.get("external_doc_id") or row.document_id),
        content=row.content,
        source_filename=row.source_filename,
        page_number=row.page_number,
        chunk_index=row.chunk_index,
        content_type=row.content_type,  # type: ignore[arg-type]
        workspace_id=workspace_key,
        metadata={
            k: v
            for k, v in (row.metadata_json or {}).items()
            if k not in {"external_doc_id", "workspace_key"}
        },
    )


def apply_chunk_filters(stmt: Any, filters: MetadataFilter | None) -> Any:
    """Apply strict SQL WHERE predicates for workspace, doc, filename, page, type, and JSONB metadata."""
    if filters is None:
        return stmt
    if filters.workspace_id is not None:
        ws_uuid = coerce_uuid(filters.workspace_id, scope="workspace")
        stmt = stmt.where(DocumentChunk.workspace_id == ws_uuid)
    if filters.doc_ids is not None:
        if not filters.doc_ids:
            return stmt.where(DocumentChunk.id.is_(None))
        # Match either deterministic UUID derived from workspace+external_id or direct UUID.
        ws_scope = filters.workspace_id or "default"
        candidate_uuids = [
            coerce_uuid(f"{ws_scope}:{doc_id}", scope="document")
            for doc_id in filters.doc_ids
        ] + [coerce_uuid(doc_id, scope="document") for doc_id in filters.doc_ids]
        stmt = stmt.where(DocumentChunk.document_id.in_(candidate_uuids))
    if filters.source_filenames is not None:
        if not filters.source_filenames:
            return stmt.where(DocumentChunk.id.is_(None))
        stmt = stmt.where(DocumentChunk.source_filename.in_(sorted(filters.source_filenames)))
    if filters.page_numbers is not None:
        if not filters.page_numbers:
            return stmt.where(DocumentChunk.id.is_(None))
        stmt = stmt.where(DocumentChunk.page_number.in_(sorted(filters.page_numbers)))
    if filters.content_types is not None:
        if not filters.content_types:
            return stmt.where(DocumentChunk.id.is_(None))
        stmt = stmt.where(DocumentChunk.content_type.in_(sorted(filters.content_types)))
    for key, expected in filters.custom.items():
        stmt = stmt.where(DocumentChunk.metadata_json[key].astext == str(expected))
    return stmt


class PgVectorStore:
    """Durable PostgreSQL + pgvector backend executing cosine ANN search directly in SQL."""

    def __init__(
        self,
        *,
        db_manager: DatabaseManager,
        embedding_provider: EmbeddingProvider,
        embedding_dimension: int | None = None,
    ) -> None:
        self._db = db_manager
        self._embedder = embedding_provider
        self._dim = embedding_dimension or db_manager.config.embedding_dimension

    @property
    def embedding_dimension(self) -> int:
        return self._dim

    @property
    def count(self) -> int:
        with self._db.session_scope() as session:
            result = session.execute(select(func.count(DocumentChunk.id))).scalar_one()
            return int(result)

    def add_documents(self, documents: list[ChunkDocument]) -> int:
        """Embed, normalize, and upsert chunks inside PostgreSQL transactions."""
        if not documents:
            return 0

        raw_vectors = self._embedder.embed_documents([doc.content for doc in documents])
        if len(raw_vectors) != len(documents):
            raise VectorStoreError(
                f"Embedding count mismatch: expected {len(documents)}, got {len(raw_vectors)}.",
                public_message="Invalid embedding output received.",
            )
        normalized_vectors = [_normalize_vector(vec, self._dim) for vec in raw_vectors]

        # Group by workspace so each transaction sets the exact RLS workspace context.
        by_workspace: dict[str, list[tuple[ChunkDocument, list[float]]]] = {}
        for doc, vec in zip(documents, normalized_vectors, strict=True):
            by_workspace.setdefault(doc.workspace_id, []).append((doc, vec))

        total_added = 0
        for ws_key, items in by_workspace.items():
            with self._db.session_scope(workspace_id=ws_key) as session:
                workspace = self._db.ensure_workspace(session, ws_key)

                # Resolve parent Document rows (creating minimal metadata rows only if absent
                # when PgVectorStore is called standalone outside DocumentService).
                doc_uuid_cache: dict[str, Any] = {}
                for chunk, _ in items:
                    if chunk.doc_id in doc_uuid_cache:
                        continue
                    existing = session.execute(
                        select(Document).where(
                            Document.workspace_id == workspace.id,
                            Document.external_id == chunk.doc_id,
                        )
                    ).scalar_one_or_none()
                    if existing is None:
                        doc_uuid = coerce_uuid(f"{ws_key}:{chunk.doc_id}", scope="document")
                        existing = Document(
                            id=doc_uuid,
                            external_id=chunk.doc_id,
                            workspace_id=workspace.id,
                            original_filename=chunk.source_filename,
                            sha256=chunk.metadata.get("sha256", f"{chunk.doc_id:0<64}"[:64]),
                            size_bytes=int(chunk.metadata.get("size_bytes", 1)),
                            total_pages=int(chunk.metadata.get("total_pages", chunk.page_number)),
                            chunk_count=0,
                            processing_status="ready",
                        )
                        session.add(existing)
                        session.flush()
                    doc_uuid_cache[chunk.doc_id] = existing.id

                rows = [
                    {
                        "id": coerce_uuid(f"{ws_key}:{chunk.chunk_id}", scope="chunk"),
                        "chunk_key": chunk.chunk_id,
                        "document_id": doc_uuid_cache[chunk.doc_id],
                        "workspace_id": workspace.id,
                        "source_filename": chunk.source_filename,
                        "page_number": chunk.page_number,
                        "chunk_index": chunk.chunk_index,
                        "content_type": chunk.content_type,
                        "content": chunk.content,
                        "content_hash": chunk.content_hash,
                        "metadata_json": {
                            **chunk.metadata,
                            "external_doc_id": chunk.doc_id,
                            "workspace_key": ws_key,
                        },
                        "embedding": vec,
                    }
                    for chunk, vec in items
                ]
                stmt = (
                    pg_insert(DocumentChunk)
                    .values(rows)
                    .on_conflict_do_nothing(constraint="uq_chunks_workspace_chunk_key")
                    .returning(DocumentChunk.id)
                )
                inserted_ids = session.execute(stmt).scalars().all()
                total_added += len(inserted_ids)

        logger.info("Upserted chunks into pgvector", extra={"added": total_added, "dimension": self._dim})
        return total_added

    def delete_by_doc_id(self, doc_id: str, *, workspace_id: str | None = None) -> int:
        """Delete chunks belonging to *doc_id* scoped strictly to *workspace_id* when supplied."""
        with self._db.session_scope(workspace_id=workspace_id) as session:
            doc_stmt = select(Document.id).where(Document.external_id == doc_id)
            if workspace_id is not None:
                ws_uuid = coerce_uuid(workspace_id, scope="workspace")
                doc_stmt = doc_stmt.where(Document.workspace_id == ws_uuid)
            doc_ids = list(session.execute(doc_stmt).scalars().all())
            if not doc_ids:
                return 0
            del_stmt = delete(DocumentChunk).where(DocumentChunk.document_id.in_(doc_ids))
            if workspace_id is not None:
                del_stmt = del_stmt.where(DocumentChunk.workspace_id == coerce_uuid(workspace_id, scope="workspace"))
            result = session.execute(del_stmt)
            return int(result.rowcount or 0)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Execute cosine similarity search directly in PostgreSQL using pgvector `<=>`."""
        if not query or not query.strip() or top_k <= 0:
            return []

        raw_q = self._embedder.embed_query(query)
        q_vec = _normalize_vector(raw_q, self._dim)
        distance_expr = DocumentChunk.embedding.cosine_distance(q_vec)

        ws_scope = filters.workspace_id if filters is not None else None
        with self._db.session_scope(workspace_id=ws_scope) as session:
            stmt = select(DocumentChunk, distance_expr.label("cosine_distance"))
            stmt = apply_chunk_filters(stmt, filters)
            stmt = stmt.order_by(distance_expr.asc()).limit(top_k)
            rows = session.execute(stmt).all()

        results: list[RetrievedChunk] = []
        for rank, (row, distance) in enumerate(rows, start=1):
            similarity = 1.0 - float(distance)
            ws_key = str((row.metadata_json or {}).get("workspace_key") or row.workspace_id)
            results.append(
                RetrievedChunk(
                    chunk=_row_to_chunk(row, ws_key),
                    score=similarity,
                    retriever="dense_pgvector",
                    rank=rank,
                    dense_score=similarity,
                )
            )
        logger.info("pgvector cosine search complete", extra={"hits": len(results), "top_k": top_k})
        return results

    def list_documents(self, *, workspace_id: str | None = None) -> list[ChunkDocument]:
        with self._db.session_scope(workspace_id=workspace_id) as session:
            stmt = select(DocumentChunk)
            if workspace_id is not None:
                stmt = stmt.where(DocumentChunk.workspace_id == coerce_uuid(workspace_id, scope="workspace"))
            stmt = stmt.order_by(DocumentChunk.page_number.asc(), DocumentChunk.chunk_index.asc())
            rows = session.execute(stmt).scalars().all()
        return [
            _row_to_chunk(row, str((row.metadata_json or {}).get("workspace_key") or row.workspace_id))
            for row in rows
        ]

    def save(self, directory: str | Path) -> None:
        # PostgreSQL persists durably on transaction commit; no local snapshot file is required.
        return None

    def load(self, directory: str | Path) -> bool:
        return self._db.ping()
