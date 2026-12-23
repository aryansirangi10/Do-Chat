"""PostgreSQL implementation of AuthRepositoryProtocol (Argon2 hashes + SHA-256 refresh tokens)."""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import delete, func, select, update

from backend.app.core.exceptions import ConflictError
from backend.app.db.base import coerce_uuid, utc_now
from backend.app.db.models import RefreshToken, User, Workspace, WorkspaceMembership
from backend.app.db.session import DatabaseManager
from backend.app.repositories.auth_protocols import (
    StoredMembership,
    StoredRefreshToken,
    StoredUser,
    StoredWorkspace,
)


def _to_user(row: User, default_ws_key: str) -> StoredUser:
    return StoredUser(
        user_id=str(row.id),
        email=row.email or "",
        display_name=row.display_name or row.external_key,
        password_hash=row.password_hash or "",
        default_workspace_id=default_ws_key,
        is_active=row.is_active,
        last_login_at=row.last_login_at,
        created_at=row.created_at,
    )


def _to_workspace(row: Workspace) -> StoredWorkspace:
    return StoredWorkspace(
        workspace_id=str(row.id),
        name=row.name,
        is_active=row.is_active,
        created_at=row.created_at,
    )


def _to_membership(row: WorkspaceMembership) -> StoredMembership:
    return StoredMembership(
        workspace_id=str(row.workspace_id),
        user_id=str(row.user_id),
        role=row.role,
        workspace_name=row.workspace.name if row.workspace else "",
        user_email=row.user.email or "" if row.user else "",
        user_display_name=(row.user.display_name or row.user.external_key) if row.user else "",
        created_at=row.created_at,
    )


def _to_refresh(row: RefreshToken) -> StoredRefreshToken:
    return StoredRefreshToken(
        token_id=str(row.id),
        user_id=str(row.user_id),
        workspace_id=str(row.workspace_id),
        token_hash=row.token_hash,
        family_id=str(row.family_id),
        expires_at=row.expires_at,
        revoked_at=row.revoked_at,
        revoked_reason=row.revoked_reason,
        replaced_by_id=str(row.replaced_by_id) if row.replaced_by_id else None,
    )


class PostgresAuthRepository:
    """Durable auth, RBAC membership, and refresh-token repository backed by PostgreSQL."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def create_user_with_workspace(
        self,
        *,
        email: str,
        display_name: str,
        password_hash: str,
        workspace_name: str,
    ) -> tuple[StoredUser, StoredWorkspace, StoredMembership]:
        normalized_email = email.strip().lower()
        ws_id = uuid.uuid4()
        user_id = uuid.uuid4()

        with self._db.session_scope(workspace_id=ws_id, user_id=user_id) as session:
            existing = session.execute(
                select(User).where(User.email == normalized_email)
            ).scalar_one_or_none()
            if existing is not None:
                raise ConflictError(
                    "Duplicate registration email.",
                    public_message="Unable to complete registration with the provided details.",
                    code="REGISTRATION_CONFLICT",
                )

            ws = Workspace(
                id=ws_id,
                external_key=str(ws_id),
                name=workspace_name.strip(),
            )
            session.add(ws)
            session.flush()

            user = User(
                id=user_id,
                workspace_id=ws.id,
                external_key=str(user_id),
                email=normalized_email,
                display_name=display_name.strip(),
                password_hash=password_hash,
                role="owner",
                is_active=True,
            )
            session.add(user)
            session.flush()

            membership = WorkspaceMembership(
                id=uuid.uuid4(),
                workspace_id=ws.id,
                user_id=user.id,
                role="owner",
            )
            session.add(membership)
            session.flush()
            session.refresh(membership)
            return _to_user(user, str(ws.id)), _to_workspace(ws), _to_membership(membership)

    def get_user_by_email(self, email: str) -> StoredUser | None:
        normalized = email.strip().lower()
        with self._db.session_scope() as session:
            row = session.execute(select(User).where(User.email == normalized)).scalar_one_or_none()
            if row is None:
                return None
            return _to_user(row, str(row.workspace_id))

    def get_user_by_id(self, user_id: str) -> StoredUser | None:
        u_uuid = coerce_uuid(user_id, scope="user")
        with self._db.session_scope(user_id=u_uuid) as session:
            row = session.get(User, u_uuid)
            if row is None:
                return None
            return _to_user(row, str(row.workspace_id))

    def update_user_password_hash(self, user_id: str, new_hash: str) -> None:
        u_uuid = coerce_uuid(user_id, scope="user")
        with self._db.session_scope(user_id=u_uuid) as session:
            session.execute(update(User).where(User.id == u_uuid).values(password_hash=new_hash))

    def update_last_login(self, user_id: str, when: datetime) -> None:
        u_uuid = coerce_uuid(user_id, scope="user")
        with self._db.session_scope(user_id=u_uuid) as session:
            session.execute(update(User).where(User.id == u_uuid).values(last_login_at=when))

    def create_workspace(self, *, name: str, owner_user_id: str) -> tuple[StoredWorkspace, StoredMembership]:
        ws_id = uuid.uuid4()
        u_uuid = coerce_uuid(owner_user_id, scope="user")
        with self._db.session_scope(workspace_id=ws_id, user_id=u_uuid) as session:
            ws = Workspace(id=ws_id, external_key=str(ws_id), name=name.strip())
            session.add(ws)
            session.flush()
            membership = WorkspaceMembership(
                id=uuid.uuid4(),
                workspace_id=ws.id,
                user_id=u_uuid,
                role="owner",
            )
            session.add(membership)
            session.flush()
            session.refresh(membership)
            return _to_workspace(ws), _to_membership(membership)

    def get_workspace(self, workspace_id: str) -> StoredWorkspace | None:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        with self._db.session_scope(workspace_id=ws_uuid) as session:
            row = session.get(Workspace, ws_uuid)
            return _to_workspace(row) if row is not None else None

    def list_user_memberships(self, user_id: str) -> list[StoredMembership]:
        u_uuid = coerce_uuid(user_id, scope="user")
        with self._db.session_scope(user_id=u_uuid) as session:
            rows = session.execute(
                select(WorkspaceMembership)
                .where(WorkspaceMembership.user_id == u_uuid)
                .order_by(WorkspaceMembership.created_at.asc())
            ).scalars().all()
            return [_to_membership(row) for row in rows]

    def get_membership(self, *, workspace_id: str, user_id: str) -> StoredMembership | None:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        u_uuid = coerce_uuid(user_id, scope="user")
        with self._db.session_scope(workspace_id=ws_uuid, user_id=u_uuid) as session:
            row = session.execute(
                select(WorkspaceMembership).where(
                    WorkspaceMembership.workspace_id == ws_uuid,
                    WorkspaceMembership.user_id == u_uuid,
                )
            ).scalar_one_or_none()
            return _to_membership(row) if row is not None else None

    def list_workspace_members(self, workspace_id: str) -> list[StoredMembership]:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        with self._db.session_scope(workspace_id=ws_uuid) as session:
            rows = session.execute(
                select(WorkspaceMembership)
                .where(WorkspaceMembership.workspace_id == ws_uuid)
                .order_by(WorkspaceMembership.created_at.asc())
            ).scalars().all()
            return [_to_membership(row) for row in rows]

    def add_membership(self, *, workspace_id: str, user_id: str, role: str) -> StoredMembership:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        u_uuid = coerce_uuid(user_id, scope="user")
        with self._db.session_scope(workspace_id=ws_uuid, user_id=u_uuid) as session:
            existing = session.execute(
                select(WorkspaceMembership).where(
                    WorkspaceMembership.workspace_id == ws_uuid,
                    WorkspaceMembership.user_id == u_uuid,
                )
            ).scalar_one_or_none()
            if existing is not None:
                raise ConflictError(
                    "User is already a member of this workspace.",
                    public_message="The user is already a member of this workspace.",
                    code="MEMBERSHIP_EXISTS",
                )
            row = WorkspaceMembership(
                id=uuid.uuid4(),
                workspace_id=ws_uuid,
                user_id=u_uuid,
                role=role,
            )
            session.add(row)
            session.flush()
            session.refresh(row)
            return _to_membership(row)

    def update_membership_role(self, *, workspace_id: str, user_id: str, role: str) -> StoredMembership | None:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        u_uuid = coerce_uuid(user_id, scope="user")
        with self._db.session_scope(workspace_id=ws_uuid, user_id=u_uuid) as session:
            row = session.execute(
                select(WorkspaceMembership).where(
                    WorkspaceMembership.workspace_id == ws_uuid,
                    WorkspaceMembership.user_id == u_uuid,
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            row.role = role
            row.updated_at = utc_now()
            session.flush()
            session.refresh(row)
            return _to_membership(row)

    def remove_membership(self, *, workspace_id: str, user_id: str) -> bool:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        u_uuid = coerce_uuid(user_id, scope="user")
        with self._db.session_scope(workspace_id=ws_uuid, user_id=u_uuid) as session:
            result = session.execute(
                delete(WorkspaceMembership).where(
                    WorkspaceMembership.workspace_id == ws_uuid,
                    WorkspaceMembership.user_id == u_uuid,
                )
            )
            return bool(result.rowcount and result.rowcount > 0)

    def count_workspace_owners(self, workspace_id: str) -> int:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        with self._db.session_scope(workspace_id=ws_uuid) as session:
            count = session.execute(
                select(func.count(WorkspaceMembership.id)).where(
                    WorkspaceMembership.workspace_id == ws_uuid,
                    WorkspaceMembership.role == "owner",
                )
            ).scalar_one()
            return int(count)

    def store_refresh_token(self, token: StoredRefreshToken) -> StoredRefreshToken:
        with self._db.session_scope(workspace_id=token.workspace_id, user_id=token.user_id) as session:
            row = RefreshToken(
                id=coerce_uuid(token.token_id, scope="refresh"),
                user_id=coerce_uuid(token.user_id, scope="user"),
                workspace_id=coerce_uuid(token.workspace_id, scope="workspace"),
                token_hash=token.token_hash,
                family_id=coerce_uuid(token.family_id, scope="family"),
                expires_at=token.expires_at,
                revoked_at=token.revoked_at,
                revoked_reason=token.revoked_reason,
                replaced_by_id=coerce_uuid(token.replaced_by_id, scope="refresh")
                if token.replaced_by_id
                else None,
            )
            session.add(row)
            session.flush()
            return _to_refresh(row)

    def get_refresh_token_by_hash(self, token_hash: str) -> StoredRefreshToken | None:
        with self._db.session_scope() as session:
            row = session.execute(
                select(RefreshToken).where(RefreshToken.token_hash == token_hash)
            ).scalar_one_or_none()
            return _to_refresh(row) if row is not None else None

    def revoke_refresh_token(
        self,
        token_id: str,
        *,
        reason: str,
        replaced_by_id: str | None = None,
    ) -> None:
        t_uuid = coerce_uuid(token_id, scope="refresh")
        repl_uuid = coerce_uuid(replaced_by_id, scope="refresh") if replaced_by_id else None
        with self._db.session_scope() as session:
            session.execute(
                update(RefreshToken)
                .where(RefreshToken.id == t_uuid)
                .values(revoked_at=utc_now(), revoked_reason=reason, replaced_by_id=repl_uuid)
            )

    def revoke_refresh_family(self, family_id: str, *, reason: str) -> int:
        f_uuid = coerce_uuid(family_id, scope="family")
        with self._db.session_scope() as session:
            result = session.execute(
                update(RefreshToken)
                .where(RefreshToken.family_id == f_uuid, RefreshToken.revoked_at.is_(None))
                .values(revoked_at=utc_now(), revoked_reason=reason)
                .returning(RefreshToken.id)
            )
            return len(result.scalars().all())
