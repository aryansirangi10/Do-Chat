"""Authentication context and provider interface preparing cleanly for Stage 6 JWT auth."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from fastapi import Request

from backend.app.core.config import APIConfig
from backend.app.core.exceptions import AuthorizationError

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


@dataclass(frozen=True, slots=True)
class AuthContext:
    """Server-verified caller identity and workspace scope."""

    user_id: str
    workspace_id: str
    roles: frozenset[str] = field(default_factory=lambda: frozenset({"member"}))
    is_authenticated: bool = False


@runtime_checkable
class AuthProviderProtocol(Protocol):
    """Pluggable authentication resolver (swapped for JWTAuthProvider in Stage 6)."""

    def resolve(self, request: Request) -> AuthContext: ...


class DevelopmentAuthProvider:
    """Stage 4 development-only auth resolver.

    Safety guarantees:
    - In ``staging`` or ``production`` environments, requests fail closed with HTTP 401.
    - Client-supplied ``X-Workspace-Id`` headers are IGNORED by default unless explicitly
      enabled via ``DOCHAT_API_ALLOW_DEV_WORKSPACE_HEADER=true`` in development mode.
    - Replaced in Stage 6 by a real JWT-verifying ``AuthProviderProtocol`` implementation.
    """

    def __init__(self, config: APIConfig) -> None:
        self._config = config

    def resolve(self, request: Request) -> AuthContext:
        if self._config.environment != "development":
            raise AuthorizationError(
                "No production AuthProvider configured.",
                public_message="Authentication is required to access this resource.",
                code="AUTH_REQUIRED",
            )

        workspace_id = self._config.dev_default_workspace_id
        if self._config.allow_dev_workspace_header:
            header_ws = request.headers.get("X-Workspace-Id", "").strip()
            if header_ws:
                if not _SAFE_ID_RE.match(header_ws):
                    raise AuthorizationError(
                        "Invalid development workspace header format.",
                        public_message="Invalid workspace identifier.",
                        code="INVALID_WORKSPACE",
                    )
                workspace_id = header_ws

        return AuthContext(
            user_id=self._config.dev_default_user_id,
            workspace_id=workspace_id,
            roles=frozenset({"dev_admin"}),
            is_authenticated=False,
        )
