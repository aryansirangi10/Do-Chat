"""BM25 lexical retriever with Unicode-aware tokenization and metadata filtering."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from backend.app.core.logging import get_logger
from backend.app.rag.models import ChunkDocument, MetadataFilter, RetrievedChunk

logger = get_logger(__name__)

# Matches Unicode word tokens (letters/digits/underscore) plus common alphanumeric codes (e.g. ISO-27001).
_TOKEN_RE = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase Unicode-safe tokenizer preserving identifiers and non-ASCII terms."""
    if not text:
        return []
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class BM25Retriever:
    """In-memory BM25Okapi lexical retriever synchronized with indexed chunks."""

    def __init__(self) -> None:
        self._documents: list[ChunkDocument] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def count(self) -> int:
        return len(self._documents)

    def _rebuild(self) -> None:
        if not self._tokenized_corpus:
            self._bm25 = None
        else:
            self._bm25 = BM25Okapi(self._tokenized_corpus)

    def add_documents(self, documents: list[ChunkDocument]) -> int:
        if not documents:
            return 0
        existing_ids = {doc.chunk_id for doc in self._documents}
        added = 0
        for doc in documents:
            if doc.chunk_id in existing_ids:
                continue
            self._documents.append(doc)
            self._tokenized_corpus.append(tokenize(doc.content))
            existing_ids.add(doc.chunk_id)
            added += 1

        if added:
            self._rebuild()
            logger.info(
                "Added chunks to BM25 index",
                extra={"added": added, "total": len(self._documents)},
            )
        return added

    def delete_by_doc_id(self, doc_id: str, *, workspace_id: str | None = None) -> int:
        keep = [
            (doc, tokens)
            for doc, tokens in zip(self._documents, self._tokenized_corpus, strict=True)
            if not (
                doc.doc_id == doc_id
                and (workspace_id is None or doc.workspace_id == workspace_id)
            )
        ]
        removed = len(self._documents) - len(keep)
        if removed:
            self._documents = [pair[0] for pair in keep]
            self._tokenized_corpus = [pair[1] for pair in keep]
            self._rebuild()
            logger.info(
                "Deleted document from BM25 index",
                extra={"doc_id": doc_id, "removed_chunks": removed, "remaining": len(self._documents)},
            )
        return removed

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        if not self._documents or self._bm25 is None or top_k <= 0:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            raw_score = float(scores[idx])
            if raw_score <= 0.0:
                continue
            doc = self._documents[idx]
            if filters is not None and not filters.matches(doc):
                continue
            results.append(
                RetrievedChunk(
                    chunk=doc,
                    score=raw_score,
                    retriever="bm25",
                    rank=len(results) + 1,
                    bm25_score=raw_score,
                )
            )
            if len(results) >= top_k:
                break

        logger.info(
            "BM25 search complete",
            extra={"hits": len(results), "top_k": top_k, "filtered": filters is not None},
        )
        return results
