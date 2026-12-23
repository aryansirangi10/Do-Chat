"""Non-durable in-memory AuthRepository for fast offline unit & API tests."""

from __future__ import annotations

import threading
import uuid
from copy import deepcopy
from datetime import datetime

from backend.app.core.exceptions import ConflictError
from backend.app.repositories.auth_protocols import (
    StoredMembership,
    StoredRefreshToken,
    StoredUser,
    StoredWorkspace,
    utc_now,
)


class InMemoryAuthRepository:
    """Thread-safe in-memory auth/RBAC/token store matching PostgresAuthRepository semantics."""

    def __init__(self) -> None:
        self._users: dict[str, StoredUser] = {}
        self._emails: dict[str, str] = {}
        self._workspaces: dict[str, StoredWorkspace] = {}
        self._memberships: dict[tuple[str, str], StoredMembership] = {}
        self._tokens: dict[str, StoredRefreshToken] = {}
        self._token_hashes: dict[str, str] = {}
        self._lock = threading.Lock()

    def create_user_with_workspace(
        self,
        *,
        email: str,
        display_name: str,
        password_hash: str,
        workspace_name: str,
    ) -> tuple[StoredUser, StoredWorkspace, StoredMembership]:
        normalized = email.strip().lower()
        with self._lock:
            if normalized in self._emails:
                raise ConflictError(
                    "Duplicate registration email.",
                    public_message="Unable to complete registration with the provided details.",
                    code="REGISTRATION_CONFLICT",
                )
            ws_id = str(uuid.uuid4())
            user_id = str(uuid.uuid4())
            ws = StoredWorkspace(workspace_id=ws_id, name=workspace_name.strip())
            user = StoredUser(
                user_id=user_id,
                email=normalized,
                display_name=display_name.strip(),
                password_hash=password_hash,
                default_workspace_id=ws_id,
            )
            mem = StoredMembership(
                workspace_id=ws_id,
                user_id=user_id,
                role="owner",
                workspace_name=ws.name,
                user_email=normalized,
                user_display_name=user.display_name,
            )
            self._workspaces[ws_id] = ws
            self._users[user_id] = user
            self._emails[normalized] = user_id
            self._memberships[(ws_id, user_id)] = mem
            return deepcopy(user), deepcopy(ws), deepcopy(mem)

    def get_user_by_email(self, email: str) -> StoredUser | None:
        with self._lock:
            uid = self._emails.get(email.strip().lower())
            return deepcopy(self._users[uid]) if uid else None

    def get_user_by_id(self, user_id: str) -> StoredUser | None:
        with self._lock:
            rec = self._users.get(user_id)
            return deepcopy(rec) if rec else None

    def update_user_password_hash(self, user_id: str, new_hash: str) -> None:
        with self._lock:
            if user_id in self._users:
                self._users[user_id].password_hash = new_hash

    def update_last_login(self, user_id: str, when: datetime) -> None:
        with self._lock:
            if user_id in self._users:
                self._users[user_id].last_login_at = when

    def create_workspace(self, *, name: str, owner_user_id: str) -> tuple[StoredWorkspace, StoredMembership]:
        with self._lock:
            ws_id = str(uuid.uuid4())
            ws = StoredWorkspace(workspace_id=ws_id, name=name.strip())
            user = self._users.get(owner_user_id)
            mem = StoredMembership(
                workspace_id=ws_id,
                user_id=owner_user_id,
                role="owner",
                workspace_name=ws.name,
                user_email=user.email if user else "",
                user_display_name=user.display_name if user else "",
            )
            self._workspaces[ws_id] = ws
            self._memberships[(ws_id, owner_user_id)] = mem
            return deepcopy(ws), deepcopy(mem)

    def get_workspace(self, workspace_id: str) -> StoredWorkspace | None:
        with self._lock:
            rec = self._workspaces.get(workspace_id)
            return deepcopy(rec) if rec else None

    def list_user_memberships(self, user_id: str) -> list[StoredMembership]:
        with self._lock:
            return [deepcopy(m) for m in self._memberships.values() if m.user_id == user_id]

    def get_membership(self, *, workspace_id: str, user_id: str) -> StoredMembership | None:
        with self._lock:
            rec = self._memberships.get((workspace_id, user_id))
            return deepcopy(rec) if rec else None

    def list_workspace_members(self, workspace_id: str) -> list[StoredMembership]:
        with self._lock:
            return [deepcopy(m) for m in self._memberships.values() if m.workspace_id == workspace_id]

    def add_membership(self, *, workspace_id: str, user_id: str, role: str) -> StoredMembership:
        with self._lock:
            key = (workspace_id, user_id)
            if key in self._memberships:
                raise ConflictError(
                    "User is already a member of this workspace.",
                    public_message="The user is already a member of this workspace.",
                    code="MEMBERSHIP_EXISTS",
                )
            ws = self._workspaces.get(workspace_id)
            user = self._users.get(user_id)
            mem = StoredMembership(
                workspace_id=workspace_id,
                user_id=user_id,
                role=role,
                workspace_name=ws.name if ws else "",
                user_email=user.email if user else "",
                user_display_name=user.display_name if user else "",
            )
            self._memberships[key] = mem
            return deepcopy(mem)

    def update_membership_role(self, *, workspace_id: str, user_id: str, role: str) -> StoredMembership | None:
        with self._lock:
            key = (workspace_id, user_id)
            mem = self._memberships.get(key)
            if mem is None:
                return None
            mem.role = role
            return deepcopy(mem)

    def remove_membership(self, *, workspace_id: str, user_id: str) -> bool:
        with self._lock:
            return self._memberships.pop((workspace_id, user_id), None) is not None

    def count_workspace_owners(self, workspace_id: str) -> int:
        with self._lock:
            return sum(
                1
                for m in self._memberships.values()
                if m.workspace_id == workspace_id and m.role == "owner"
            )

    def store_refresh_token(self, token: StoredRefreshToken) -> StoredRefreshToken:
        with self._lock:
            stored = deepcopy(token)
            self._tokens[stored.token_id] = stored
            self._token_hashes[stored.token_hash] = stored.token_id
            return deepcopy(stored)

    def get_refresh_token_by_hash(self, token_hash: str) -> StoredRefreshToken | None:
        with self._lock:
            tid = self._token_hashes.get(token_hash)
            return deepcopy(self._tokens[tid]) if tid else None

    def revoke_refresh_token(
        self,
        token_id: str,
        *,
        reason: str,
        replaced_by_id: str | None = None,
    ) -> None:
        with self._lock:
            rec = self._tokens.get(token_id)
            if rec is not None:
                rec.revoked_at = utc_now()
                rec.revoked_reason = reason
                rec.replaced_by_id = replaced_by_id

    def revoke_refresh_family(self, family_id: str, *, reason: str) -> int:
        count = 0
        now = utc_now()
        with self._lock:
            for rec in self._tokens.values():
                if rec.family_id == family_id and rec.revoked_at is None:
                    rec.revoked_at = now
                    rec.revoked_reason = reason
                    count += 1
        return count
