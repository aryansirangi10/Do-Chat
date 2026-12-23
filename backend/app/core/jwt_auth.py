"""Production JWTAuthProvider verifying token signature, claims, AND live workspace membership."""

from __future__ import annotations

from fastapi import Request

from backend.app.core.auth_security import JWTService
from backend.app.core.exceptions import AuthorizationError, ForbiddenError
from backend.app.core.security import AuthContext
from backend.app.repositories.auth_protocols import AuthRepositoryProtocol


def extract_bearer_token(request: Request) -> str:
    """Extract JWT strictly from the Authorization: Bearer header."""
    header = request.headers.get("Authorization", "").strip()
    if not header:
        raise AuthorizationError(
            "Missing Authorization header.",
            public_message="Authentication is required to access this resource.",
            code="AUTH_REQUIRED",
        )
    parts = header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise AuthorizationError(
            "Malformed Authorization header.",
            public_message="Authentication must use Bearer token scheme.",
            code="AUTH_INVALID_SCHEME",
        )
    return parts[1].strip()


class JWTAuthProvider:
    """Production AuthProviderProtocol implementation backed by live membership verification.

    Security guarantees:
    - Validates signature, algorithm allowlist, issuer, audience, expiration, and required claims.
    - Never trusts a client-supplied ``X-Workspace-Id`` header as proof of membership.
    - Checks ``AuthRepositoryProtocol.get_membership()`` on every request so role changes
      and membership removals take effect immediately without waiting for token expiry.
    """

    def __init__(self, *, jwt_service: JWTService, auth_repository: AuthRepositoryProtocol) -> None:
        self._jwt = jwt_service
        self._repo = auth_repository

    def resolve(self, request: Request) -> AuthContext:
        raw_token = extract_bearer_token(request)
        claims = self._jwt.decode_access_token(raw_token)

        user = self._repo.get_user_by_id(claims.user_id)
        if user is None or not user.is_active:
            raise AuthorizationError(
                "Token subject user not found or inactive.",
                public_message="Authentication is required to access this resource.",
                code="USER_INACTIVE",
            )

        # Allow switching active workspace via header ONLY after verifying live membership.
        requested_ws = request.headers.get("X-Workspace-Id", "").strip()
        target_workspace_id = requested_ws or claims.workspace_id

        membership = self._repo.get_membership(
            workspace_id=target_workspace_id,
            user_id=user.user_id,
        )
        if membership is None:
            raise ForbiddenError(
                "Caller is not a member of the requested workspace.",
                public_message="You do not have access to this workspace.",
                code="WORKSPACE_ACCESS_DENIED",
            )

        return AuthContext(
            user_id=user.user_id,
            workspace_id=membership.workspace_id,
            roles=frozenset({membership.role}),
            is_authenticated=True,
        )
