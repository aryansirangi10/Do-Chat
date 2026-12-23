"""Document ingestion and management service reusing Stage 2 RAG modules."""

from __future__ import annotations

import hashlib

from backend.app.core.config import RAGConfig
from backend.app.core.exceptions import NotFoundError, PayloadTooLargeError
from backend.app.core.logging import get_logger
from backend.app.core.security import AuthContext
from backend.app.rag.chunker import DocumentChunker
from backend.app.rag.hybrid import HybridRetriever
from backend.app.rag.pdf_loader import PDFLoader
from backend.app.rag.validation import compute_sha256, sanitize_filename
from backend.app.repositories.protocols import DocumentRepositoryProtocol, StoredDocument
from backend.app.storage.protocols import ObjectStorageProtocol

logger = get_logger(__name__)


def _workspace_scoped_doc_id(workspace_id: str, sha256: str) -> str:
    """Derive a deterministic per-workspace document ID so identical PDFs across tenants never collide."""
    digest = hashlib.sha256(f"{workspace_id}:{sha256}".encode()).hexdigest()
    return digest[:16]


class DocumentService:
    """Coordinates PDF validation, extraction, chunking, indexing, and tenant-scoped CRUD."""

    def __init__(
        self,
        *,
        loader: PDFLoader,
        chunker: DocumentChunker,
        retriever: HybridRetriever,
        repository: DocumentRepositoryProtocol,
        rag_config: RAGConfig,
        object_storage: ObjectStorageProtocol | None = None,
    ) -> None:
        self._loader = loader
        self._chunker = chunker
        self._retriever = retriever
        self._repository = repository
        self._rag_config = rag_config
        self._object_storage = object_storage

    def upload_pdf(
        self,
        *,
        data: bytes,
        filename: str,
        auth: AuthContext,
    ) -> tuple[StoredDocument, bool]:
        """Validate, extract, chunk, index, and record a PDF strictly within *auth.workspace_id*."""
        if len(data) > self._rag_config.max_pdf_size_bytes:
            limit_mb = self._rag_config.max_pdf_size_bytes / (1024 * 1024)
            raise PayloadTooLargeError(
                f"Upload size {len(data)} exceeds limit {self._rag_config.max_pdf_size_bytes}.",
                public_message=f"The uploaded PDF exceeds the maximum allowed size of {limit_mb:.1f} MB.",
                code="PDF_TOO_LARGE",
            )

        safe_name = sanitize_filename(filename)
        if data:
            sha256 = compute_sha256(data)
            existing = self._repository.find_by_sha256(sha256, workspace_id=auth.workspace_id)
            if existing is not None:
                logger.info(
                    "Duplicate PDF upload reused existing record",
                    extra={"document_id": existing.document_id, "workspace_id": auth.workspace_id},
                )
                return existing, True
            doc_id = _workspace_scoped_doc_id(auth.workspace_id, sha256)
        else:
            doc_id = None

        extraction = self._loader.load_bytes(
            data,
            original_filename=safe_name,
            doc_id=doc_id,
        )
        chunks = self._chunker.chunk_extraction(
            extraction,
            workspace_id=auth.workspace_id,
            extra_metadata={"owner_user_id": auth.user_id},
        )
        self._retriever.index_documents(chunks)

        storage_key: str | None = None
        if self._object_storage is not None:
            storage_key = self._object_storage.put(
                workspace_id=auth.workspace_id,
                object_name=f"{extraction.doc_id}_{extraction.source_filename}",
                data=data,
            )

        record = StoredDocument(
            document_id=extraction.doc_id,
            workspace_id=auth.workspace_id,
            owner_user_id=auth.user_id,
            filename=extraction.source_filename,
            sha256=extraction.sha256,
            size_bytes=extraction.size_bytes,
            total_pages=extraction.total_pages,
            chunk_count=len(chunks),
            tables_extracted=extraction.tables_extracted,
            ocr_used=extraction.ocr_used,
            storage_key=storage_key,
            warnings=list(extraction.warnings),
        )
        try:
            saved = self._repository.save(record)
        except Exception:
            # Clean up newly indexed vectors and stored PDF if metadata persistence fails.
            self._retriever.delete_document(extraction.doc_id, workspace_id=auth.workspace_id)
            if self._object_storage is not None and storage_key is not None:
                self._object_storage.delete(storage_key=storage_key, workspace_id=auth.workspace_id)
            raise
        logger.info(
            "Document uploaded and indexed",
            extra={
                "document_id": saved.document_id,
                "workspace_id": auth.workspace_id,
                "total_pages": saved.total_pages,
                "chunk_count": saved.chunk_count,
            },
        )
        return saved, False

    def list_documents(self, *, auth: AuthContext) -> list[StoredDocument]:
        return self._repository.list_by_workspace(workspace_id=auth.workspace_id)

    def get_document(self, document_id: str, *, auth: AuthContext) -> StoredDocument:
        record = self._repository.get(document_id, workspace_id=auth.workspace_id)
        if record is None:
            raise NotFoundError(
                f"Document '{document_id}' not found in workspace '{auth.workspace_id}'.",
                public_message="The requested document was not found.",
                code="DOCUMENT_NOT_FOUND",
            )
        return record

    def delete_document(self, document_id: str, *, auth: AuthContext) -> None:
        existing = self._repository.get(document_id, workspace_id=auth.workspace_id)
        if existing is None:
            raise NotFoundError(
                f"Document '{document_id}' not found in workspace '{auth.workspace_id}'.",
                public_message="The requested document was not found.",
                code="DOCUMENT_NOT_FOUND",
            )
        self._retriever.delete_document(document_id, workspace_id=auth.workspace_id)
        self._repository.delete(document_id, workspace_id=auth.workspace_id)
        if self._object_storage is not None and existing.storage_key is not None:
            self._object_storage.delete(storage_key=existing.storage_key, workspace_id=auth.workspace_id)
        logger.info(
            "Document deleted",
            extra={"document_id": document_id, "workspace_id": auth.workspace_id},
        )
