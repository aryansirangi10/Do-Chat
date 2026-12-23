"""Typed data models for documents, retrieval results, filters, and built context."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.documents import Document

ContentType = Literal["text", "table", "ocr"]
ExtractionMethod = Literal["pypdf", "ocr", "empty", "failed"]


@dataclass(frozen=True, slots=True)
class ChunkDocument:
    """Single indexed chunk with full source and page-level provenance."""

    chunk_id: str
    doc_id: str
    content: str
    source_filename: str
    page_number: int
    chunk_index: int
    content_type: ContentType = "text"
    workspace_id: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        """SHA-256 hex digest of normalized chunk content."""
        normalized = " ".join(self.content.lower().split())
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def to_langchain_document(self) -> Document:
        """Convert to a LangChain Document preserving provenance metadata."""
        merged_metadata = {
            **self.metadata,
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "source_filename": self.source_filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "content_type": self.content_type,
            "workspace_id": self.workspace_id,
        }
        return Document(page_content=self.content, metadata=merged_metadata)

    def to_dict(self) -> dict[str, Any]:
        """Serialize cleanly to JSON-compatible dict (never pickle)."""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "content": self.content,
            "source_filename": self.source_filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "content_type": self.content_type,
            "workspace_id": self.workspace_id,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChunkDocument:
        """Reconstruct a ChunkDocument from validated JSON dictionary."""
        return cls(
            chunk_id=str(data["chunk_id"]),
            doc_id=str(data["doc_id"]),
            content=str(data["content"]),
            source_filename=str(data["source_filename"]),
            page_number=int(data["page_number"]),
            chunk_index=int(data["chunk_index"]),
            content_type=data.get("content_type", "text"),
            workspace_id=str(data.get("workspace_id", "default")),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(slots=True)
class PageContent:
    """Extracted content for a single 1-based PDF page."""

    page_number: int
    text: str = ""
    tables: list[str] = field(default_factory=list)
    extraction_method: ExtractionMethod = "empty"
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ExtractionResult:
    """Result of validating and extracting an entire PDF document."""

    doc_id: str
    source_filename: str
    sha256: str
    size_bytes: int
    total_pages: int
    pages: list[PageContent]
    ocr_used: bool = False
    tables_extracted: int = 0
    warnings: list[str] = field(default_factory=list)

    @property
    def has_extractable_content(self) -> bool:
        return any(page.text.strip() or page.tables for page in self.pages)


@dataclass(frozen=True, slots=True)
class MetadataFilter:
    """Filter predicate enforced across dense, BM25, and hybrid retrievers."""

    workspace_id: str | None = None
    doc_ids: frozenset[str] | None = None
    source_filenames: frozenset[str] | None = None
    page_numbers: frozenset[int] | None = None
    content_types: frozenset[ContentType] | None = None
    custom: dict[str, Any] = field(default_factory=dict)

    def matches(self, doc: ChunkDocument) -> bool:
        """Return True iff *doc* satisfies every active filter constraint."""
        if self.workspace_id is not None and doc.workspace_id != self.workspace_id:
            return False
        if self.doc_ids is not None and doc.doc_id not in self.doc_ids:
            return False
        if self.source_filenames is not None and doc.source_filename not in self.source_filenames:
            return False
        if self.page_numbers is not None and doc.page_number not in self.page_numbers:
            return False
        if self.content_types is not None and doc.content_type not in self.content_types:
            return False
        return all(doc.metadata.get(key) == expected for key, expected in self.custom.items())


@dataclass(slots=True)
class RetrievedChunk:
    """Scored retrieval hit retaining per-stage scores for evaluation and debugging."""

    chunk: ChunkDocument
    score: float
    retriever: str
    rank: int
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass(slots=True)
class BuiltContext:
    """Token-bounded prompt context with full traceability of included and dropped chunks."""

    formatted_context: str
    included_chunks: list[RetrievedChunk]
    dropped_chunks: list[RetrievedChunk]
    total_tokens: int
    max_tokens: int
    truncated: bool = False
