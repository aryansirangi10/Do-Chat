"""PostgreSQL full-text search retriever using GIN-indexed tsvector + websearch_to_tsquery.

Trade-off note vs. BM25Okapi:
PostgreSQL FTS (``ts_rank_cd``) provides durable, transactional, SQL-filterable lexical
search without holding the entire corpus in application RAM. It is NOT mathematically
identical to BM25Okapi (which applies corpus-level IDF saturation ``k1`` and document-length
normalization ``b``). Use BM25Retriever for single-node benchmarking or exact BM25 scoring.
"""

from __future__ import annotations

from sqlalchemy import func, select

from backend.app.core.logging import get_logger
from backend.app.db.models import DocumentChunk
from backend.app.db.session import DatabaseManager
from backend.app.rag.models import ChunkDocument, MetadataFilter, RetrievedChunk
from backend.app.rag.pgvector_store import _row_to_chunk, apply_chunk_filters

logger = get_logger(__name__)


class PostgresFullTextRetriever:
    """Durable lexical retriever sharing the same search contract as BM25Retriever."""

    def __init__(self, *, db_manager: DatabaseManager, language: str = "english") -> None:
        self._db = db_manager
        self._language = language

    @property
    def count(self) -> int:
        with self._db.session_scope() as session:
            return int(session.execute(select(func.count(DocumentChunk.id))).scalar_one())

    def add_documents(self, documents: list[ChunkDocument]) -> int:
        # search_vector is a PostgreSQL GENERATED STORED column populated automatically
        # when PgVectorStore inserts into document_chunks.
        return 0

    def delete_by_doc_id(self, doc_id: str, *, workspace_id: str | None = None) -> int:
        # Handled atomically by document/chunk cascade deletion in PostgreSQL.
        return 0

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        if not query or not query.strip() or top_k <= 0:
            return []

        ts_query = func.websearch_to_tsquery(self._language, query.strip())
        rank_expr = func.ts_rank_cd(DocumentChunk.search_vector, ts_query)
        ws_scope = filters.workspace_id if filters is not None else None

        with self._db.session_scope(workspace_id=ws_scope) as session:
            stmt = select(DocumentChunk, rank_expr.label("fts_rank")).where(
                DocumentChunk.search_vector.op("@@")(ts_query)
            )
            stmt = apply_chunk_filters(stmt, filters)
            stmt = stmt.order_by(rank_expr.desc()).limit(top_k)
            rows = session.execute(stmt).all()

        results: list[RetrievedChunk] = []
        for rank, (row, score) in enumerate(rows, start=1):
            ws_key = str((row.metadata_json or {}).get("workspace_key") or row.workspace_id)
            numeric = float(score)
            results.append(
                RetrievedChunk(
                    chunk=_row_to_chunk(row, ws_key),
                    score=numeric,
                    retriever="postgres_fts",
                    rank=rank,
                    bm25_score=numeric,
                )
            )
        logger.info("PostgreSQL FTS search complete", extra={"hits": len(results), "top_k": top_k})
        return results
