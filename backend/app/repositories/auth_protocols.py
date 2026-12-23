"""Auth, Workspace Membership, and Refresh Token repository protocols."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable


def utc_now() -> datetime:
    return datetime.now(tz=UTC)


@dataclass(slots=True)
class StoredUser:
    user_id: str
    email: str
    display_name: str
    password_hash: str
    default_workspace_id: str
    is_active: bool = True
    last_login_at: datetime | None = None
    created_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class StoredWorkspace:
    workspace_id: str
    name: str
    is_active: bool = True
    created_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class StoredMembership:
    workspace_id: str
    user_id: str
    role: str
    workspace_name: str = ""
    user_email: str = ""
    user_display_name: str = ""
    created_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class StoredRefreshToken:
    token_id: str
    user_id: str
    workspace_id: str
    token_hash: str
    family_id: str
    expires_at: datetime
    revoked_at: datetime | None = None
    revoked_reason: str | None = None
    replaced_by_id: str | None = None


@runtime_checkable
class AuthRepositoryProtocol(Protocol):
    """Replaceable persistence layer for users, workspaces, memberships, and hashed refresh tokens."""

    def create_user_with_workspace(
        self,
        *,
        email: str,
        display_name: str,
        password_hash: str,
        workspace_name: str,
    ) -> tuple[StoredUser, StoredWorkspace, StoredMembership]: ...

    def get_user_by_email(self, email: str) -> StoredUser | None: ...

    def get_user_by_id(self, user_id: str) -> StoredUser | None: ...

    def update_user_password_hash(self, user_id: str, new_hash: str) -> None: ...

    def update_last_login(self, user_id: str, when: datetime) -> None: ...

    def create_workspace(self, *, name: str, owner_user_id: str) -> tuple[StoredWorkspace, StoredMembership]: ...

    def get_workspace(self, workspace_id: str) -> StoredWorkspace | None: ...

    def list_user_memberships(self, user_id: str) -> list[StoredMembership]: ...

    def get_membership(self, *, workspace_id: str, user_id: str) -> StoredMembership | None: ...

    def list_workspace_members(self, workspace_id: str) -> list[StoredMembership]: ...

    def add_membership(self, *, workspace_id: str, user_id: str, role: str) -> StoredMembership: ...

    def update_membership_role(self, *, workspace_id: str, user_id: str, role: str) -> StoredMembership | None: ...

    def remove_membership(self, *, workspace_id: str, user_id: str) -> bool: ...

    def count_workspace_owners(self, workspace_id: str) -> int: ...

    def store_refresh_token(self, token: StoredRefreshToken) -> StoredRefreshToken: ...

    def get_refresh_token_by_hash(self, token_hash: str) -> StoredRefreshToken | None: ...

    def revoke_refresh_token(
        self,
        token_id: str,
        *,
        reason: str,
        replaced_by_id: str | None = None,
    ) -> None: ...

    def revoke_refresh_family(self, family_id: str, *, reason: str) -> int: ...
