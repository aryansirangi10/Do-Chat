"""Configurable recursive and semantic-boundary chunking with full provenance."""

from __future__ import annotations

import re
from typing import Any, Protocol

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.core.config import RAGConfig
from backend.app.core.exceptions import ChunkingError, ConfigurationError
from backend.app.core.logging import get_logger
from backend.app.rag.cleaner import detect_prompt_injection_signals
from backend.app.rag.models import ChunkDocument, ContentType, ExtractionResult

logger = get_logger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।。])\s+|\n{2,}")


class _SentenceEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class DocumentChunker:
    """Split extracted PDF pages into metadata-rich text, OCR, and table chunks."""

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        embedding_provider: _SentenceEmbedder | None = None,
    ) -> None:
        self._config = config or RAGConfig()
        self._embedding_provider = embedding_provider
        self._recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._config.chunk_size,
            chunk_overlap=self._config.chunk_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", "; ", " ", ""],
            length_function=len,
        )

    def chunk_extraction(
        self,
        extraction: ExtractionResult,
        *,
        workspace_id: str = "default",
        extra_metadata: dict[str, Any] | None = None,
    ) -> list[ChunkDocument]:
        """Chunk every page of an ExtractionResult while keeping exact 1-based page numbers."""
        if not extraction.has_extractable_content:
            raise ChunkingError(
                f"No extractable text or tables in '{extraction.source_filename}'.",
                public_message="No extractable text or tables were found in the uploaded PDF.",
                code="PDF_NO_EXTRACTABLE_TEXT",
            )

        base_meta: dict[str, Any] = {
            "sha256": extraction.sha256,
            "total_pages": extraction.total_pages,
            **(extra_metadata or {}),
        }
        chunks: list[ChunkDocument] = []

        for page in extraction.pages:
            page_chunk_idx = 0

            # Keep extracted text/OCR chunks tagged with their exact extraction method.
            if page.text.strip():
                content_type: ContentType = "ocr" if page.extraction_method == "ocr" else "text"
                segments = self._split_text(page.text)
                for segment in segments:
                    stripped = segment.strip()
                    if len(stripped) < self._config.min_chunk_length:
                        continue
                    signals = detect_prompt_injection_signals(stripped)
                    metadata = {
                        **base_meta,
                        "extraction_method": page.extraction_method,
                        "untrusted_content": True,
                        "injection_signals": signals,
                    }
                    chunks.append(
                        ChunkDocument(
                            chunk_id=f"{extraction.doc_id}:p{page.page_number}:c{page_chunk_idx}",
                            doc_id=extraction.doc_id,
                            content=stripped,
                            source_filename=extraction.source_filename,
                            page_number=page.page_number,
                            chunk_index=page_chunk_idx,
                            content_type=content_type,
                            workspace_id=workspace_id,
                            metadata=metadata,
                        )
                    )
                    page_chunk_idx += 1

            # Emit each table as its own chunk so rows/columns remain intact.
            for table_idx, table_md in enumerate(page.tables):
                stripped_table = table_md.strip()
                if not stripped_table:
                    continue
                signals = detect_prompt_injection_signals(stripped_table)
                metadata = {
                    **base_meta,
                    "extraction_method": "pdfplumber_table",
                    "table_index": table_idx,
                    "untrusted_content": True,
                    "injection_signals": signals,
                }
                chunks.append(
                    ChunkDocument(
                        chunk_id=f"{extraction.doc_id}:p{page.page_number}:t{table_idx}",
                        doc_id=extraction.doc_id,
                        content=stripped_table,
                        source_filename=extraction.source_filename,
                        page_number=page.page_number,
                        chunk_index=page_chunk_idx,
                        content_type="table",
                        workspace_id=workspace_id,
                        metadata=metadata,
                    )
                )
                page_chunk_idx += 1

        if not chunks:
            raise ChunkingError(
                f"All extracted text from '{extraction.source_filename}' fell below min_chunk_length={self._config.min_chunk_length}.",
                public_message="The extracted PDF text was too short to index.",
                code="PDF_TEXT_TOO_SHORT",
            )

        logger.info(
            "Document chunked",
            extra={
                "doc_id": extraction.doc_id,
                "file": extraction.source_filename,
                "strategy": self._config.chunking_strategy,
                "chunk_count": len(chunks),
            },
        )
        return chunks

    def _split_text(self, text: str) -> list[str]:
        if self._config.chunking_strategy == "recursive":
            return self._recursive_splitter.split_text(text)
        return self._semantic_split(text)

    def _semantic_split(self, text: str) -> list[str]:
        if self._embedding_provider is None:
            raise ConfigurationError(
                "Semantic chunking requires an embedding_provider.",
                public_message="Semantic chunking is misconfigured.",
            )

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if len(sentences) <= 1:
            return self._recursive_splitter.split_text(text)

        vectors = [np.asarray(vec, dtype=np.float32) for vec in self._embedding_provider.embed_documents(sentences)]
        similarities = [
            _cosine_similarity(vectors[i], vectors[i + 1])
            for i in range(len(vectors) - 1)
        ]

        if self._config.semantic_similarity_threshold is not None:
            cutoff = self._config.semantic_similarity_threshold
        else:
            # Break at the lowest (100 - percentile)% similarity transitions.
            distance_percentile = 100.0 - self._config.semantic_breakpoint_percentile
            cutoff = float(np.percentile(similarities, distance_percentile))

        groups: list[str] = []
        current: list[str] = [sentences[0]]
        current_len = len(sentences[0])

        for idx, sim in enumerate(similarities):
            next_sentence = sentences[idx + 1]
            next_len = len(next_sentence)
            should_break = sim < cutoff or (current_len + 1 + next_len > self._config.chunk_size)

            if should_break:
                groups.append(" ".join(current))
                current = [next_sentence]
                current_len = next_len
            else:
                current.append(next_sentence)
                current_len += 1 + next_len

        if current:
            groups.append(" ".join(current))

        # Guard against single oversized sentences exceeding chunk_size.
        final_chunks: list[str] = []
        for group in groups:
            if len(group) > self._config.chunk_size:
                final_chunks.extend(self._recursive_splitter.split_text(group))
            else:
                final_chunks.append(group)
        return final_chunks
