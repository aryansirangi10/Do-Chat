"""Document upload, listing, inspection, and deletion endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile, status

from backend.app.core.exceptions import PayloadTooLargeError, PDFValidationError
from backend.app.core.rbac import Permission
from backend.app.core.security import AuthContext
from backend.app.dependencies.auth import (
    enforce_rate_limit,
    get_container,
    get_document_service,
    require_permission,
)
from backend.app.dependencies.container import AppContainer
from backend.app.repositories.protocols import StoredDocument
from backend.app.schemas.common import DeleteResponse, ErrorResponse
from backend.app.schemas.documents import (
    DocumentListResponse,
    DocumentSchema,
    DocumentUploadResponse,
)
from backend.app.services.document_service import DocumentService

router = APIRouter(
    prefix="/documents",
    tags=["documents"],
    dependencies=[Depends(enforce_rate_limit)],
    responses={
        401: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
)


def _to_schema(doc: StoredDocument) -> DocumentSchema:
    return DocumentSchema(
        document_id=doc.document_id,
        filename=doc.filename,
        sha256=doc.sha256,
        size_bytes=doc.size_bytes,
        total_pages=doc.total_pages,
        chunk_count=doc.chunk_count,
        tables_extracted=doc.tables_extracted,
        ocr_used=doc.ocr_used,
        warnings=doc.warnings,
        created_at=doc.created_at,
    )


async def _read_bounded_upload(upload: UploadFile, max_bytes: int) -> bytes:
    """Read uploaded bytes in chunks, aborting immediately if payload exceeds *max_bytes*."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 64 * 1024
    while True:
        piece = await upload.read(chunk_size)
        if not piece:
            break
        total += len(piece)
        if total > max_bytes:
            limit_mb = max_bytes / (1024 * 1024)
            raise PayloadTooLargeError(
                f"Streaming upload exceeded limit {max_bytes}.",
                public_message=f"The uploaded PDF exceeds the maximum allowed size of {limit_mb:.1f} MB.",
                code="PDF_TOO_LARGE",
            )
        chunks.append(piece)
    return b"".join(chunks)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a PDF document",
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
)
async def upload_document(
    file: UploadFile = File(..., description="PDF document to validate, extract, chunk, and index."),
    auth: AuthContext = Depends(require_permission(Permission.DOCUMENT_WRITE)),
    service: DocumentService = Depends(get_document_service),
    container: AppContainer = Depends(get_container),
) -> DocumentUploadResponse:
    if not file.filename:
        raise PDFValidationError(
            "Uploaded file is missing filename.",
            public_message="A valid PDF filename is required.",
            code="PDF_MISSING_FILENAME",
        )
    data = await _read_bounded_upload(file, container.rag_config.max_pdf_size_bytes)
    record, deduplicated = service.upload_pdf(data=data, filename=file.filename, auth=auth)
    return DocumentUploadResponse(document=_to_schema(record), deduplicated=deduplicated)


@router.get("", response_model=DocumentListResponse, summary="List documents in workspace")
def list_documents(
    auth: AuthContext = Depends(require_permission(Permission.DOCUMENT_READ)),
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    docs = service.list_documents(auth=auth)
    return DocumentListResponse(documents=[_to_schema(doc) for doc in docs], total=len(docs))


@router.get(
    "/{document_id}",
    response_model=DocumentSchema,
    summary="Get document metadata",
    responses={404: {"model": ErrorResponse}},
)
def get_document(
    document_id: str,
    auth: AuthContext = Depends(require_permission(Permission.DOCUMENT_READ)),
    service: DocumentService = Depends(get_document_service),
) -> DocumentSchema:
    return _to_schema(service.get_document(document_id, auth=auth))


@router.delete(
    "/{document_id}",
    response_model=DeleteResponse,
    summary="Delete document and indexed chunks",
    responses={404: {"model": ErrorResponse}},
)
def delete_document(
    document_id: str,
    auth: AuthContext = Depends(require_permission(Permission.DOCUMENT_DELETE)),
    service: DocumentService = Depends(get_document_service),
) -> DeleteResponse:
    service.delete_document(document_id, auth=auth)
    return DeleteResponse(deleted=True, resource_id=document_id)
