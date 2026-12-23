"""Hybrid retrieval combining dense vectors + BM25 via Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from backend.app.core.config import RAGConfig
from backend.app.core.exceptions import RetrievalError
from backend.app.core.logging import get_logger
from backend.app.rag.bm25 import tokenize
from backend.app.rag.models import ChunkDocument, MetadataFilter, RetrievedChunk
from backend.app.rag.reranker import RerankerProtocol
from backend.app.rag.vector_store import VectorStoreProtocol

logger = get_logger(__name__)


@runtime_checkable
class LexicalRetrieverProtocol(Protocol):
    """Common interface satisfied by BM25Retriever (dev) and PostgresFullTextRetriever (prod)."""

    def add_documents(self, documents: list[ChunkDocument]) -> int: ...

    def delete_by_doc_id(self, doc_id: str, *, workspace_id: str | None = None) -> int: ...

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]: ...


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    *,
    rrf_k: int = 60,
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse dense and lexical rankings using weighted Reciprocal Rank Fusion.

    Formula:
        ``rrf_score(d) = w_dense / (rrf_k + rank_dense(d)) + w_bm25 / (rrf_k + rank_bm25(d))``

    Uses ranks rather than raw scores so incompatible score scales (cosine similarity vs.
    unbounded BM25) combine cleanly without brittle score normalization.
    """
    if rrf_k <= 0:
        raise RetrievalError("rrf_k must be positive.", public_message="Invalid fusion configuration.")
    if dense_weight < 0 or bm25_weight < 0 or (dense_weight == 0 and bm25_weight == 0):
        raise RetrievalError(
            "Fusion weights must be non-negative with at least one positive weight.",
            public_message="Invalid fusion configuration.",
        )

    fused: dict[str, RetrievedChunk] = {}

    for fallback_rank, hit in enumerate(dense_results, start=1):
        rank = hit.rank if hit.rank > 0 else fallback_rank
        cid = hit.chunk.chunk_id
        contribution = dense_weight / (rrf_k + rank)
        existing = fused.get(cid)
        if existing is None:
            fused[cid] = RetrievedChunk(
                chunk=hit.chunk,
                score=contribution,
                retriever="hybrid_rrf",
                rank=0,
                dense_score=hit.dense_score if hit.dense_score is not None else hit.score,
                bm25_score=None,
                rrf_score=contribution,
            )
        else:
            existing.score += contribution
            existing.rrf_score = existing.score
            if existing.dense_score is None:
                existing.dense_score = hit.dense_score if hit.dense_score is not None else hit.score

    for fallback_rank, hit in enumerate(bm25_results, start=1):
        rank = hit.rank if hit.rank > 0 else fallback_rank
        cid = hit.chunk.chunk_id
        contribution = bm25_weight / (rrf_k + rank)
        existing = fused.get(cid)
        if existing is None:
            fused[cid] = RetrievedChunk(
                chunk=hit.chunk,
                score=contribution,
                retriever="hybrid_rrf",
                rank=0,
                dense_score=None,
                bm25_score=hit.bm25_score if hit.bm25_score is not None else hit.score,
                rrf_score=contribution,
            )
        else:
            existing.score += contribution
            existing.rrf_score = existing.score
            if existing.bm25_score is None:
                existing.bm25_score = hit.bm25_score if hit.bm25_score is not None else hit.score

    ordered = sorted(
        fused.values(),
        key=lambda item: (
            item.score,
            item.dense_score if item.dense_score is not None else float("-inf"),
            item.bm25_score if item.bm25_score is not None else float("-inf"),
        ),
        reverse=True,
    )

    if top_k is not None:
        ordered = ordered[:top_k]

    for new_rank, item in enumerate(ordered, start=1):
        item.rank = new_rank

    return ordered


def deduplicate_chunks(
    hits: list[RetrievedChunk],
    *,
    near_duplicate_jaccard_threshold: float = 0.85,
) -> list[RetrievedChunk]:
    """Remove exact and near-duplicate chunks while preserving the highest-ranked hit."""
    if not hits:
        return []

    kept: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    seen_token_sets: list[frozenset[str]] = []

    for hit in hits:
        cid = hit.chunk.chunk_id
        if cid in seen_ids:
            continue

        content_hash = hit.chunk.content_hash
        if content_hash in seen_hashes:
            continue

        tokens = frozenset(tokenize(hit.chunk.content))
        is_near_dup = False
        if tokens and near_duplicate_jaccard_threshold < 1.0:
            for prev_tokens in seen_token_sets:
                if not prev_tokens:
                    continue
                union_len = len(tokens | prev_tokens)
                if union_len == 0:
                    continue
                jaccard = len(tokens & prev_tokens) / union_len
                if jaccard >= near_duplicate_jaccard_threshold:
                    is_near_dup = True
                    break

        if is_near_dup:
            continue

        seen_ids.add(cid)
        seen_hashes.add(content_hash)
        seen_token_sets.append(tokens)
        kept.append(hit)

    for new_rank, item in enumerate(kept, start=1):
        item.rank = new_rank

    return kept


class HybridRetriever:
    """Orchestrates dense retrieval, BM25, RRF fusion, deduplication, and reranking."""

    def __init__(
        self,
        vector_store: VectorStoreProtocol,
        bm25_retriever: LexicalRetrieverProtocol,
        *,
        reranker: RerankerProtocol | None = None,
        config: RAGConfig | None = None,
    ) -> None:
        self._vector_store = vector_store
        self._bm25 = bm25_retriever
        self._reranker = reranker
        self._config = config or RAGConfig()

    def index_documents(self, documents: list[ChunkDocument]) -> int:
        """Index chunks into both dense and BM25 stores atomically per call."""
        dense_added = self._vector_store.add_documents(documents)
        self._bm25.add_documents(documents)
        return dense_added

    def delete_document(self, doc_id: str, *, workspace_id: str | None = None) -> int:
        """Remove a document's chunks from both dense and BM25 stores."""
        removed = self._vector_store.delete_by_doc_id(doc_id, workspace_id=workspace_id)
        self._bm25.delete_by_doc_id(doc_id, workspace_id=workspace_id)
        return removed

    def retrieve(
        self,
        query: str,
        *,
        filters: MetadataFilter | None = None,
        top_k: int | None = None,
        use_reranker: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Run the full configurable hybrid retrieval pipeline."""
        if not query or not query.strip():
            return []

        final_k = top_k if top_k is not None else self._config.final_top_k
        should_rerank = (
            self._config.enable_reranking if use_reranker is None else use_reranker
        ) and self._reranker is not None

        dense_hits = self._vector_store.search(
            query,
            top_k=self._config.dense_top_k,
            filters=filters,
        )
        bm25_hits = self._bm25.search(
            query,
            top_k=self._config.bm25_top_k,
            filters=filters,
        )

        # Fuse up to hybrid_top_k (or final_k when reranking is disabled) before reranking.
        fusion_k = max(self._config.hybrid_top_k, final_k) if should_rerank else final_k
        candidates = reciprocal_rank_fusion(
            dense_hits,
            bm25_hits,
            rrf_k=self._config.rrf_k,
            dense_weight=self._config.dense_weight,
            bm25_weight=self._config.bm25_weight,
            top_k=fusion_k * 2 if self._config.enable_deduplication else fusion_k,
        )

        if self._config.enable_deduplication:
            candidates = deduplicate_chunks(
                candidates,
                near_duplicate_jaccard_threshold=self._config.near_duplicate_jaccard_threshold,
            )

        candidates = candidates[:fusion_k]

        if self._config.min_score_threshold is not None:
            candidates = [hit for hit in candidates if hit.score >= self._config.min_score_threshold]

        if should_rerank and self._reranker is not None:
            candidates = self._reranker.rerank(
                query,
                candidates,
                top_k=final_k,
                score_threshold=self._config.reranker_score_threshold,
            )
        else:
            candidates = candidates[:final_k]

        for rank, item in enumerate(candidates, start=1):
            item.rank = rank

        logger.info(
            "Hybrid retrieval complete",
            extra={
                "dense_hits": len(dense_hits),
                "bm25_hits": len(bm25_hits),
                "returned": len(candidates),
                "reranked": should_rerank,
            },
        )
        return candidates
