"""Document management API schemas."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class DocumentSchema(BaseModel):
    """Public metadata for an indexed PDF document."""

    document_id: str = Field(examples=["a1b2c3d4e5f60718"])
    filename: str = Field(examples=["q2_earnings_report.pdf"])
    sha256: str = Field(examples=["9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"])
    size_bytes: int = Field(ge=1, examples=[245120])
    total_pages: int = Field(ge=1, examples=[12])
    chunk_count: int = Field(ge=1, examples=[34])
    tables_extracted: int = Field(ge=0, examples=[3])
    ocr_used: bool = False
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime


class DocumentUploadResponse(BaseModel):
    """Response returned after validating, extracting, chunking, and indexing a PDF."""

    document: DocumentSchema
    deduplicated: bool = Field(
        default=False,
        description="True if an identical file (by SHA-256) was already indexed in this workspace.",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "document": {
                    "document_id": "a1b2c3d4e5f60718",
                    "filename": "q2_earnings_report.pdf",
                    "sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
                    "size_bytes": 245120,
                    "total_pages": 12,
                    "chunk_count": 34,
                    "tables_extracted": 3,
                    "ocr_used": False,
                    "warnings": [],
                    "created_at": "2026-12-22T13:50:00Z",
                },
                "deduplicated": False,
            }
        }
    }


class DocumentListResponse(BaseModel):
    """Paginated/flat listing of documents in the caller's workspace."""

    documents: list[DocumentSchema]
    total: int = Field(ge=0)
