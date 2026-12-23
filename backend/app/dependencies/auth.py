"""FastAPI dependencies for container access, JWT/dev auth, RBAC, and rate limiting."""

from __future__ import annotations

from collections.abc import Callable

from fastapi import Depends, Request

from backend.app.core.exceptions import ConfigurationError, RateLimitExceededError
from backend.app.core.rbac import Permission, assert_permission
from backend.app.core.security import AuthContext
from backend.app.dependencies.container import AppContainer
from backend.app.services.auth_service import AuthService, WorkspaceService
from backend.app.services.chat_service import ChatService
from backend.app.services.document_service import DocumentService


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_auth_context(
    request: Request,
    container: AppContainer = Depends(get_container),
) -> AuthContext:
    """Resolve authenticated identity and verified workspace membership server-side."""
    return container.auth_provider.resolve(request)


def require_permission(permission: Permission) -> Callable[[AuthContext], AuthContext]:
    """Build a FastAPI dependency enforcing an RBAC *permission* (returns HTTP 403 otherwise)."""

    def _dependency(auth: AuthContext = Depends(get_auth_context)) -> AuthContext:
        assert_permission(auth.roles, permission)
        return auth

    return _dependency


def enforce_rate_limit(
    auth: AuthContext = Depends(get_auth_context),
    container: AppContainer = Depends(get_container),
) -> None:
    """Enforce configurable per-user/workspace sliding-window rate limits."""
    if not container.api_config.rate_limit_enabled:
        return
    key = f"{auth.workspace_id}:{auth.user_id}"
    decision = container.rate_limiter.check(key)
    if not decision.allowed:
        raise RateLimitExceededError(
            f"Rate limit exceeded for key '{key}'.",
            details={"retry_after_seconds": decision.retry_after_seconds},
        )


def enforce_auth_rate_limit(
    request: Request,
    container: AppContainer = Depends(get_container),
) -> None:
    """Stricter IP-based rate limit for register/login/refresh brute-force protection."""
    if not container.api_config.rate_limit_enabled:
        return
    host = request.client.host if request.client and request.client.host else "unknown"
    key = f"auth:{request.url.path}:{host}"
    decision = container.auth_rate_limiter.check(key)
    if not decision.allowed:
        raise RateLimitExceededError(
            "Authentication rate limit exceeded.",
            details={"retry_after_seconds": decision.retry_after_seconds},
        )


def get_document_service(container: AppContainer = Depends(get_container)) -> DocumentService:
    return container.document_service


def get_chat_service(container: AppContainer = Depends(get_container)) -> ChatService:
    return container.chat_service


def get_auth_service(container: AppContainer = Depends(get_container)) -> AuthService:
    if container.auth_service is None:
        raise ConfigurationError(
            "Authentication service requires DOCHAT_AUTH_JWT_SECRET_KEY (>= 32 chars).",
            public_message="Authentication service is not configured.",
        )
    return container.auth_service


def get_workspace_service(container: AppContainer = Depends(get_container)) -> WorkspaceService:
    return container.workspace_service
