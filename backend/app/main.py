"""FastAPI application factory, middleware, sanitized exception handlers, and OpenAPI config."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.v1 import api_v1_router
from backend.app.api.v1.health import router as health_router
from backend.app.core.auth_security import WeakPasswordError
from backend.app.core.exceptions import (
    AuthorizationError,
    ConflictError,
    DoChatError,
    ForbiddenError,
    NotFoundError,
    PayloadTooLargeError,
    PDFExtractionError,
    PDFValidationError,
    RateLimitExceededError,
)
from backend.app.core.logging import configure_logging, get_logger
from backend.app.dependencies.container import AppContainer, build_default_container
from backend.app.schemas.common import ErrorResponse

logger = get_logger(__name__)

_TAGS_METADATA = [
    {"name": "health", "description": "Liveness and readiness probes."},
    {"name": "auth", "description": "Argon2id registration, login, JWT refresh rotation, logout, and profile."},
    {"name": "workspaces", "description": "Workspace creation and RBAC-enforced membership management."},
    {"name": "documents", "description": "Workspace-scoped PDF upload, listing, inspection, and deletion."},
    {"name": "chat", "description": "Grounded Agentic RAG QA, SSE streaming, comparison, and summarization."},
    {"name": "conversations", "description": "Workspace-scoped conversation history management."},
]


def _status_code_for_error(exc: DoChatError) -> int:
    if isinstance(exc, AuthorizationError):
        return 401
    if isinstance(exc, ForbiddenError):
        return 403
    if isinstance(exc, NotFoundError):
        return 404
    if isinstance(exc, ConflictError):
        return 409
    if isinstance(exc, PayloadTooLargeError):
        return 413
    if isinstance(exc, RateLimitExceededError):
        return 429
    if isinstance(exc, (PDFValidationError, PDFExtractionError, WeakPasswordError)):
        return 400
    return 500


def create_app(container: AppContainer | None = None) -> FastAPI:
    """Create and configure a self-contained FastAPI application instance."""
    resolved_container = container or build_default_container()
    api_cfg = resolved_container.api_config

    from backend.app.core.config import validate_production_settings

    validate_production_settings(
        api_cfg,
        resolved_container.auth_config,
        resolved_container.db_config,
    )

    configure_logging(
        level=resolved_container.rag_config.log_level,
        log_format=resolved_container.rag_config.log_format,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(
            "DocChat API starting",
            extra={
                "version": api_cfg.version,
                "environment": api_cfg.environment,
                "persistence_mode": resolved_container.persistence_mode,
            },
        )
        yield
        if resolved_container.database_manager is not None:
            resolved_container.database_manager.dispose()
        logger.info("DocChat API shutting down")

    app = FastAPI(
        title=api_cfg.title,
        version=api_cfg.version,
        description=(
            "Production-oriented modular monolith API for DocChat Agentic RAG Knowledge "
            "Intelligence Platform. Enforces workspace-scoped access, Stage 2 PDF validation "
            "and hybrid retrieval, Stage 3 grounded LangGraph verification, Stage 5 "
            "PostgreSQL/pgvector persistence with Row-Level Security, and Stage 6 "
            "Argon2id + JWT + refresh-token rotation + RBAC authorization.\n\n"
            "**Authentication:** Production mode enforces fail-closed JWT Bearer auth "
            "(`DOCHAT_AUTH_ENABLED=true`) and server-side workspace RBAC membership checks."
        ),
        openapi_tags=_TAGS_METADATA,
        debug=api_cfg.debug,
        lifespan=lifespan,
    )
    app.state.container = resolved_container

    app.add_middleware(
        CORSMiddleware,
        allow_origins=api_cfg.cors_origins,
        allow_credentials=api_cfg.cors_allow_credentials,
        allow_methods=api_cfg.cors_allow_methods,
        allow_headers=api_cfg.cors_allow_headers,
    )

    @app.middleware("http")
    async def security_and_request_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > api_cfg.max_request_body_bytes:
                    error = ErrorResponse(
                        error_code="PAYLOAD_TOO_LARGE",
                        message="The request payload exceeds the maximum allowed size.",
                        request_id=request_id,
                    )
                    return JSONResponse(status_code=413, content=error.model_dump())
            except ValueError:
                pass

        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"

        logger.info(
            "HTTP request completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": elapsed_ms,
            },
        )
        return response

    @app.exception_handler(DoChatError)
    async def dochat_error_handler(request: Request, exc: DoChatError) -> JSONResponse:
        status_code = _status_code_for_error(exc)
        request_id = getattr(request.state, "request_id", None)
        logger.warning(
            "Domain error handled",
            extra={
                "request_id": request_id,
                "error_code": exc.code,
                "status_code": status_code,
            },
        )
        headers: dict[str, str] = {}
        if isinstance(exc, RateLimitExceededError) and "retry_after_seconds" in exc.details:
            headers["Retry-After"] = str(exc.details["retry_after_seconds"])
        body = ErrorResponse(
            error_code=exc.code,
            message=exc.public_message,
            request_id=request_id,
        )
        return JSONResponse(status_code=status_code, content=body.model_dump(), headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.info(
            "Request validation failed",
            extra={"request_id": request_id, "error_count": len(exc.errors())},
        )
        body = ErrorResponse(
            error_code="VALIDATION_ERROR",
            message="The request payload is invalid. Please check required fields and types.",
            request_id=request_id,
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)
        logger.error(
            "Unhandled server exception",
            extra={"request_id": request_id, "error_type": type(exc).__name__},
        )
        body = ErrorResponse(
            error_code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
            request_id=request_id,
        )
        return JSONResponse(status_code=500, content=body.model_dump())

    app.include_router(health_router)
    app.include_router(api_v1_router)
    return app


# ASGI entrypoint for uvicorn: `uvicorn backend.app.main:app --reload`
app = create_app()
