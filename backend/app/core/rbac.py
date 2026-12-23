"""Role-Based Access Control (RBAC) definitions and permission matrix."""

from __future__ import annotations

from enum import StrEnum

from backend.app.core.exceptions import ForbiddenError


class WorkspaceRole(StrEnum):
    OWNER = "owner"
    ADMIN = "admin"
    MEMBER = "member"
    VIEWER = "viewer"


class Permission(StrEnum):
    WORKSPACE_MANAGE = "workspace:manage"
    WORKSPACE_DELETE = "workspace:delete"
    MEMBER_LIST = "member:list"
    MEMBER_MANAGE = "member:manage"
    DOCUMENT_READ = "document:read"
    DOCUMENT_WRITE = "document:write"
    DOCUMENT_DELETE = "document:delete"
    CHAT_QUERY = "chat:query"
    CONVERSATION_READ = "conversation:read"
    CONVERSATION_DELETE = "conversation:delete"


_ALL_PERMISSIONS: frozenset[Permission] = frozenset(Permission)

ROLE_PERMISSIONS: dict[str, frozenset[Permission]] = {
    WorkspaceRole.OWNER.value: _ALL_PERMISSIONS,
    WorkspaceRole.ADMIN.value: frozenset(
        {
            Permission.MEMBER_LIST,
            Permission.MEMBER_MANAGE,
            Permission.DOCUMENT_READ,
            Permission.DOCUMENT_WRITE,
            Permission.DOCUMENT_DELETE,
            Permission.CHAT_QUERY,
            Permission.CONVERSATION_READ,
            Permission.CONVERSATION_DELETE,
        }
    ),
    WorkspaceRole.MEMBER.value: frozenset(
        {
            Permission.DOCUMENT_READ,
            Permission.DOCUMENT_WRITE,
            Permission.CHAT_QUERY,
            Permission.CONVERSATION_READ,
            Permission.CONVERSATION_DELETE,
        }
    ),
    WorkspaceRole.VIEWER.value: frozenset(
        {
            Permission.DOCUMENT_READ,
            Permission.CONVERSATION_READ,
        }
    ),
    # Preserved strictly for DevelopmentAuthProvider in local development mode only.
    "dev_admin": _ALL_PERMISSIONS,
}


def has_permission(roles: frozenset[str], permission: Permission) -> bool:
    """Return True iff any role in *roles* grants *permission*."""
    return any(permission in ROLE_PERMISSIONS.get(role, frozenset()) for role in roles)


def assert_permission(roles: frozenset[str], permission: Permission) -> None:
    """Raise HTTP 403 ForbiddenError if *roles* lack *permission*."""
    if not has_permission(roles, permission):
        raise ForbiddenError(
            f"Missing required permission '{permission.value}'.",
            public_message="You do not have permission to perform this action.",
            code="INSUFFICIENT_PERMISSIONS",
        )


def can_manage_role_assignment(
    *,
    actor_role: str,
    target_current_role: str | None,
    new_role: str | None,
) -> bool:
    """Prevent privilege escalation: admins cannot grant owner or modify/remove owners."""
    if actor_role == WorkspaceRole.OWNER.value or actor_role == "dev_admin":
        return True
    if actor_role == WorkspaceRole.ADMIN.value:
        if target_current_role == WorkspaceRole.OWNER.value:
            return False
        return new_role != WorkspaceRole.OWNER.value
    return False
