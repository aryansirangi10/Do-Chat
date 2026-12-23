"""Common REST API response schemas."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Sanitized public error payload returned by all exception handlers."""

    error_code: str = Field(examples=["PDF_INVALID_HEADER"])
    message: str = Field(examples=["The uploaded file does not appear to be a valid PDF document."])
    request_id: str | None = Field(default=None, examples=["7f1b4d8e-2c41-4a7f-9b81-2d3f12a40e11"])

    model_config = {
        "json_schema_extra": {
            "example": {
                "error_code": "PDF_INVALID_HEADER",
                "message": "The uploaded file does not appear to be a valid PDF document.",
                "request_id": "7f1b4d8e-2c41-4a7f-9b81-2d3f12a40e11",
            }
        }
    }


class HealthResponse(BaseModel):
    """Liveness check response."""

    status: Literal["ok"] = "ok"
    service: str = "dochat-api"
    version: str


class ReadinessResponse(BaseModel):
    """Readiness probe reporting non-sensitive subsystem status."""

    status: Literal["ready", "degraded"]
    environment: str
    checks: dict[str, str]
    persistence_mode: Literal["in_memory_dev", "postgresql_pgvector"] = "in_memory_dev"


class DeleteResponse(BaseModel):
    """Confirmation payload for resource deletion endpoints."""

    deleted: bool = True
    resource_id: str
