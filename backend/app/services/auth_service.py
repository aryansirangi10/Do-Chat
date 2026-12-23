"""Authentication, refresh-token rotation/reuse detection, and workspace RBAC services."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from backend.app.core.auth_security import (
    Argon2PasswordHasher,
    JWTService,
    LoginAttemptTracker,
    generate_refresh_token,
    hash_refresh_token,
    validate_password_strength,
)
from backend.app.core.config import AuthConfig
from backend.app.core.exceptions import (
    AuthorizationError,
    ConflictError,
    ForbiddenError,
    NotFoundError,
    RateLimitExceededError,
)
from backend.app.core.logging import get_logger
from backend.app.core.rbac import (
    Permission,
    WorkspaceRole,
    assert_permission,
    can_manage_role_assignment,
)
from backend.app.core.security import AuthContext
from backend.app.repositories.auth_protocols import (
    AuthRepositoryProtocol,
    StoredMembership,
    StoredRefreshToken,
    StoredUser,
    StoredWorkspace,
)
from backend.app.schemas.auth import TokenPairResponse, UserProfileSchema

logger = get_logger(__name__)


def _to_profile(user: StoredUser, *, workspace_id: str, role: str) -> UserProfileSchema:
    return UserProfileSchema(
        user_id=user.user_id,
        email=user.email,
        display_name=user.display_name,
        active_workspace_id=workspace_id,
        active_role=role,
        is_active=user.is_active,
        created_at=user.created_at,
    )


class AuthService:
    """Coordinates registration, login, Argon2id hashing, JWT issuing, and refresh rotation."""

    def __init__(
        self,
        *,
        config: AuthConfig,
        repository: AuthRepositoryProtocol,
        password_hasher: Argon2PasswordHasher,
        jwt_service: JWTService,
        login_tracker: LoginAttemptTracker | None = None,
    ) -> None:
        self._config = config
        self._repo = repository
        self._hasher = password_hasher
        self._jwt = jwt_service
        self._tracker = login_tracker or LoginAttemptTracker(
            max_attempts=config.login_max_failed_attempts,
            lockout_seconds=config.login_lockout_seconds,
        )

    def _issue_token_pair(
        self,
        *,
        user: StoredUser,
        workspace_id: str,
        role: str,
        family_id: str | None = None,
    ) -> tuple[TokenPairResponse, StoredRefreshToken]:
        access_token, _jti, expires_at = self._jwt.create_access_token(
            user_id=user.user_id,
            workspace_id=workspace_id,
            role=role,
        )
        now = datetime.now(tz=UTC)
        raw_refresh = generate_refresh_token()
        refresh_record = StoredRefreshToken(
            token_id=str(uuid.uuid4()),
            user_id=user.user_id,
            workspace_id=workspace_id,
            token_hash=hash_refresh_token(raw_refresh),
            family_id=family_id or str(uuid.uuid4()),
            expires_at=now + timedelta(days=self._config.refresh_token_ttl_days),
        )
        self._repo.store_refresh_token(refresh_record)
        expires_in = max(1, int((expires_at - now).total_seconds()))
        return (
            TokenPairResponse(
                access_token=access_token,
                refresh_token=raw_refresh,
                token_type="bearer",
                expires_in=expires_in,
                user=_to_profile(user, workspace_id=workspace_id, role=role),
            ),
            refresh_record,
        )

    def register(
        self,
        *,
        email: str,
        password: str,
        display_name: str,
        workspace_name: str | None = None,
    ) -> TokenPairResponse:
        validate_password_strength(
            password,
            min_length=self._config.password_min_length,
            max_length=self._config.password_max_length,
        )
        pw_hash = self._hasher.hash(password)
        ws_title = (workspace_name or f"{display_name.strip()}'s Workspace").strip()
        user, workspace, membership = self._repo.create_user_with_workspace(
            email=email,
            display_name=display_name,
            password_hash=pw_hash,
            workspace_name=ws_title,
        )
        logger.info("User registered", extra={"user_id": user.user_id, "workspace_id": workspace.workspace_id})
        pair, _ = self._issue_token_pair(
            user=user,
            workspace_id=workspace.workspace_id,
            role=membership.role,
        )
        return pair

    def login(self, *, email: str, password: str, client_ip: str = "unknown") -> TokenPairResponse:
        normalized = email.strip().lower()
        lock_key = f"login:{normalized}:{client_ip}"
        locked, retry_after = self._tracker.is_locked(lock_key)
        if locked:
            raise RateLimitExceededError(
                "Login temporarily locked due to repeated failures.",
                public_message="Too many failed login attempts. Please try again later.",
                details={"retry_after_seconds": retry_after},
            )

        user = self._repo.get_user_by_email(normalized)
        if user is None or not user.password_hash:
            # Constant-work dummy verify mitigates account-enumeration timing differences.
            self._hasher.verify_dummy(password)
            self._tracker.record_failure(lock_key)
            raise AuthorizationError(
                "Login failed for unknown account.",
                public_message="Invalid email or password.",
                code="INVALID_CREDENTIALS",
            )

        if not self._hasher.verify(password, user.password_hash):
            self._tracker.record_failure(lock_key)
            raise AuthorizationError(
                "Login failed due to invalid password.",
                public_message="Invalid email or password.",
                code="INVALID_CREDENTIALS",
            )

        if not user.is_active:
            raise AuthorizationError(
                "Inactive account attempted login.",
                public_message="Invalid email or password.",
                code="INVALID_CREDENTIALS",
            )

        self._tracker.reset(lock_key)

        if self._hasher.needs_rehash(user.password_hash):
            self._repo.update_user_password_hash(user.user_id, self._hasher.hash(password))

        memberships = self._repo.list_user_memberships(user.user_id)
        if not memberships:
            raise ForbiddenError(
                "Authenticated user has no active workspace membership.",
                public_message="No active workspace is assigned to this account.",
                code="NO_WORKSPACE",
            )

        active = next(
            (m for m in memberships if m.workspace_id == user.default_workspace_id),
            memberships[0],
        )
        self._repo.update_last_login(user.user_id, datetime.now(tz=UTC))
        logger.info("User logged in", extra={"user_id": user.user_id, "workspace_id": active.workspace_id})
        pair, _ = self._issue_token_pair(
            user=user,
            workspace_id=active.workspace_id,
            role=active.role,
        )
        return pair

    def refresh(self, *, raw_refresh_token: str) -> TokenPairResponse:
        token_hash = hash_refresh_token(raw_refresh_token)
        record = self._repo.get_refresh_token_by_hash(token_hash)
        if record is None:
            raise AuthorizationError(
                "Unknown refresh token.",
                public_message="Invalid or expired refresh token.",
                code="REFRESH_TOKEN_INVALID",
            )

        # Reuse detection: presenting an already-rotated/revoked token revokes the entire family.
        if record.revoked_at is not None:
            revoked_count = self._repo.revoke_refresh_family(
                record.family_id,
                reason="reuse_detected",
            )
            logger.warning(
                "Refresh token reuse detected; revoked token family",
                extra={
                    "user_id": record.user_id,
                    "family_id": record.family_id,
                    "revoked_count": revoked_count,
                },
            )
            raise AuthorizationError(
                "Refresh token reuse detected.",
                public_message="Invalid or expired refresh token.",
                code="REFRESH_TOKEN_REUSED",
            )

        now = datetime.now(tz=UTC)
        exp = record.expires_at if record.expires_at.tzinfo else record.expires_at.replace(tzinfo=UTC)
        if exp <= now:
            self._repo.revoke_refresh_token(record.token_id, reason="expired")
            raise AuthorizationError(
                "Refresh token expired.",
                public_message="Invalid or expired refresh token.",
                code="REFRESH_TOKEN_EXPIRED",
            )

        user = self._repo.get_user_by_id(record.user_id)
        if user is None or not user.is_active:
            self._repo.revoke_refresh_family(record.family_id, reason="user_inactive")
            raise AuthorizationError(
                "Refresh token user inactive.",
                public_message="Invalid or expired refresh token.",
                code="USER_INACTIVE",
            )

        membership = self._repo.get_membership(
            workspace_id=record.workspace_id,
            user_id=user.user_id,
        )
        if membership is None:
            self._repo.revoke_refresh_family(record.family_id, reason="membership_removed")
            raise ForbiddenError(
                "Refresh token workspace membership revoked.",
                public_message="You no longer have access to this workspace.",
                code="WORKSPACE_ACCESS_DENIED",
            )

        pair, new_record = self._issue_token_pair(
            user=user,
            workspace_id=membership.workspace_id,
            role=membership.role,
            family_id=record.family_id,
        )
        self._repo.revoke_refresh_token(
            record.token_id,
            reason="rotated",
            replaced_by_id=new_record.token_id,
        )
        logger.info("Refresh token rotated", extra={"user_id": user.user_id, "family_id": record.family_id})
        return pair

    def logout(self, *, raw_refresh_token: str) -> None:
        token_hash = hash_refresh_token(raw_refresh_token)
        record = self._repo.get_refresh_token_by_hash(token_hash)
        if record is not None and record.revoked_at is None:
            self._repo.revoke_refresh_family(record.family_id, reason="logout")
            logger.info("Refresh token family revoked on logout", extra={"user_id": record.user_id})

    def get_profile(self, *, auth: AuthContext) -> UserProfileSchema:
        user = self._repo.get_user_by_id(auth.user_id)
        if user is None:
            raise AuthorizationError(
                "Authenticated user profile missing.",
                public_message="Authentication is required to access this resource.",
                code="USER_NOT_FOUND",
            )
        active_role = next(iter(auth.roles), "member")
        return _to_profile(user, workspace_id=auth.workspace_id, role=active_role)


class WorkspaceService:
    """Workspace creation and RBAC-enforced membership management."""

    def __init__(self, *, repository: AuthRepositoryProtocol) -> None:
        self._repo = repository

    def _require_workspace_permission(
        self,
        *,
        workspace_id: str,
        auth: AuthContext,
        permission: Permission,
    ) -> StoredMembership:
        membership = self._repo.get_membership(workspace_id=workspace_id, user_id=auth.user_id)
        if membership is None:
            raise ForbiddenError(
                "Caller is not a member of the target workspace.",
                public_message="You do not have access to this workspace.",
                code="WORKSPACE_ACCESS_DENIED",
            )
        assert_permission(frozenset({membership.role}), permission)
        return membership

    def create_workspace(self, *, name: str, auth: AuthContext) -> tuple[StoredWorkspace, StoredMembership]:
        return self._repo.create_workspace(name=name, owner_user_id=auth.user_id)

    def list_user_workspaces(self, *, auth: AuthContext) -> list[StoredMembership]:
        return self._repo.list_user_memberships(auth.user_id)

    def list_members(self, *, workspace_id: str, auth: AuthContext) -> list[StoredMembership]:
        self._require_workspace_permission(
            workspace_id=workspace_id,
            auth=auth,
            permission=Permission.MEMBER_LIST,
        )
        return self._repo.list_workspace_members(workspace_id)

    def add_member(
        self,
        *,
        workspace_id: str,
        email: str,
        role: str,
        auth: AuthContext,
    ) -> StoredMembership:
        actor = self._require_workspace_permission(
            workspace_id=workspace_id,
            auth=auth,
            permission=Permission.MEMBER_MANAGE,
        )
        if not can_manage_role_assignment(
            actor_role=actor.role,
            target_current_role=None,
            new_role=role,
        ):
            raise ForbiddenError(
                "Admin cannot assign owner role.",
                public_message="You do not have permission to assign this role.",
                code="ROLE_ESCALATION_DENIED",
            )
        target_user = self._repo.get_user_by_email(email)
        if target_user is None or not target_user.is_active:
            raise NotFoundError(
                "Target user account not found.",
                public_message="Unable to add member with the provided email.",
                code="MEMBER_NOT_FOUND",
            )
        membership = self._repo.add_membership(
            workspace_id=workspace_id,
            user_id=target_user.user_id,
            role=role,
        )
        logger.info(
            "Workspace member added",
            extra={"workspace_id": workspace_id, "member_user_id": target_user.user_id, "role": role},
        )
        return membership

    def update_member_role(
        self,
        *,
        workspace_id: str,
        target_user_id: str,
        new_role: str,
        auth: AuthContext,
    ) -> StoredMembership:
        actor = self._require_workspace_permission(
            workspace_id=workspace_id,
            auth=auth,
            permission=Permission.MEMBER_MANAGE,
        )
        target = self._repo.get_membership(workspace_id=workspace_id, user_id=target_user_id)
        if target is None:
            raise NotFoundError(
                "Target membership not found.",
                public_message="Workspace member not found.",
                code="MEMBER_NOT_FOUND",
            )
        if not can_manage_role_assignment(
            actor_role=actor.role,
            target_current_role=target.role,
            new_role=new_role,
        ):
            raise ForbiddenError(
                "Insufficient role hierarchy to change target member role.",
                public_message="You do not have permission to change this member's role.",
                code="ROLE_ESCALATION_DENIED",
            )
        if (
            target.role == WorkspaceRole.OWNER.value
            and new_role != WorkspaceRole.OWNER.value
            and self._repo.count_workspace_owners(workspace_id) <= 1
        ):
            raise ConflictError(
                "Cannot demote the last workspace owner.",
                public_message="A workspace must retain at least one owner.",
                code="LAST_OWNER_PROTECTED",
            )
        updated = self._repo.update_membership_role(
            workspace_id=workspace_id,
            user_id=target_user_id,
            role=new_role,
        )
        assert updated is not None
        return updated

    def remove_member(
        self,
        *,
        workspace_id: str,
        target_user_id: str,
        auth: AuthContext,
    ) -> None:
        actor = self._require_workspace_permission(
            workspace_id=workspace_id,
            auth=auth,
            permission=Permission.MEMBER_MANAGE,
        )
        target = self._repo.get_membership(workspace_id=workspace_id, user_id=target_user_id)
        if target is None:
            raise NotFoundError(
                "Target membership not found.",
                public_message="Workspace member not found.",
                code="MEMBER_NOT_FOUND",
            )
        if not can_manage_role_assignment(
            actor_role=actor.role,
            target_current_role=target.role,
            new_role=None,
        ):
            raise ForbiddenError(
                "Admin cannot remove an owner.",
                public_message="You do not have permission to remove this member.",
                code="ROLE_ESCALATION_DENIED",
            )
        if (
            target.role == WorkspaceRole.OWNER.value
            and self._repo.count_workspace_owners(workspace_id) <= 1
        ):
            raise ConflictError(
                "Cannot remove the last workspace owner.",
                public_message="A workspace must retain at least one owner.",
                code="LAST_OWNER_PROTECTED",
            )
        self._repo.remove_membership(workspace_id=workspace_id, user_id=target_user_id)
        logger.info(
            "Workspace member removed",
            extra={"workspace_id": workspace_id, "member_user_id": target_user_id},
        )
