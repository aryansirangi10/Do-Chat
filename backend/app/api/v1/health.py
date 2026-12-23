"""Liveness and readiness probe endpoints."""

from __future__ import annotations

import os

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse

from backend.app.dependencies.auth import get_container
from backend.app.dependencies.container import AppContainer
from backend.app.schemas.common import HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness check")
def health_check(container: AppContainer = Depends(get_container)) -> HealthResponse:
    """Return service liveness metadata without probing external dependencies."""
    return HealthResponse(status="ok", version=container.api_config.version)


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness check",
    responses={503: {"model": ReadinessResponse}},
)
def readiness_check(container: AppContainer = Depends(get_container)):
    """Report readiness of core subsystems without leaking secret values or paths."""
    has_gemini_key = bool(container.agent_config.google_api_key or os.getenv("GOOGLE_API_KEY"))
    auth_mode = container.auth_mode
    db_ok = True
    db_status = "disabled_in_memory"
    if container.database_manager is not None:
        db_ok = container.database_manager.ping()
        db_status = "ok" if db_ok else "unreachable"

    checks = {
        "api": "ok",
        "database": db_status,
        "vector_store": "pgvector" if container.database_manager is not None else "faiss_local",
        "workflow": "ok",
        "llm_credentials": "configured" if has_gemini_key else "missing",
        "auth_provider": auth_mode,
    }
    # Degrade readiness when database is unreachable or production lacks LLM credentials.
    is_degraded = (not db_ok) or (container.api_config.environment == "production" and not has_gemini_key)
    payload = ReadinessResponse(
        status="degraded" if is_degraded else "ready",
        environment=container.api_config.environment,
        checks=checks,
        persistence_mode=container.persistence_mode,  # type: ignore[arg-type]
    )
    if is_degraded:
        return JSONResponse(status_code=503, content=payload.model_dump())
    return payload
