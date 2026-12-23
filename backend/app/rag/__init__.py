"""Stage 2 Advanced RAG retrieval pipeline exports."""

from backend.app.rag.bm25 import BM25Retriever, tokenize
from backend.app.rag.chunker import DocumentChunker
from backend.app.rag.cleaner import clean_text, detect_prompt_injection_signals
from backend.app.rag.context_builder import ContextBuilder, TokenCounter
from backend.app.rag.embeddings import EmbeddingProvider, HuggingFaceEmbeddingsProvider
from backend.app.rag.hybrid import (
    HybridRetriever,
    LexicalRetrieverProtocol,
    deduplicate_chunks,
    reciprocal_rank_fusion,
)
from backend.app.rag.models import (
    BuiltContext,
    ChunkDocument,
    ExtractionResult,
    MetadataFilter,
    PageContent,
    RetrievedChunk,
)
from backend.app.rag.pdf_loader import OCRCapabilities, PDFLoader, detect_ocr_capabilities
from backend.app.rag.pgvector_store import PgVectorStore
from backend.app.rag.postgres_fts import PostgresFullTextRetriever
from backend.app.rag.reranker import CrossEncoderReranker, RerankerProtocol
from backend.app.rag.validation import (
    ValidatedPDF,
    compute_sha256,
    safe_temp_pdf,
    sanitize_filename,
    validate_pdf_bytes,
)
from backend.app.rag.vector_store import FAISSVectorStore, VectorStoreProtocol

__all__ = [
    "BM25Retriever",
    "BuiltContext",
    "ChunkDocument",
    "ContextBuilder",
    "CrossEncoderReranker",
    "DocumentChunker",
    "EmbeddingProvider",
    "ExtractionResult",
    "FAISSVectorStore",
    "HuggingFaceEmbeddingsProvider",
    "HybridRetriever",
    "LexicalRetrieverProtocol",
    "MetadataFilter",
    "OCRCapabilities",
    "PDFLoader",
    "PageContent",
    "PgVectorStore",
    "PostgresFullTextRetriever",
    "RerankerProtocol",
    "RetrievedChunk",
    "TokenCounter",
    "ValidatedPDF",
    "VectorStoreProtocol",
    "clean_text",
    "compute_sha256",
    "deduplicate_chunks",
    "detect_ocr_capabilities",
    "detect_prompt_injection_signals",
    "reciprocal_rank_fusion",
    "safe_temp_pdf",
    "sanitize_filename",
    "tokenize",
    "validate_pdf_bytes",
]
