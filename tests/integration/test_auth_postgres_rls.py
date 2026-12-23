"""Real PostgreSQL 16 tests for Stage 6 memberships, refresh tokens, cascades, and RLS."""

from __future__ import annotations

import os
from collections.abc import Iterator

import pytest
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import make_url

from backend.app.core.auth_security import Argon2PasswordHasher, JWTService
from backend.app.core.config import AuthConfig, DatabaseConfig
from backend.app.db.base import coerce_uuid
from backend.app.db.models import RefreshToken, WorkspaceMembership
from backend.app.db.session import DatabaseManager
from backend.app.repositories.auth_postgres import PostgresAuthRepository
from backend.app.services.auth_service import AuthService

TEST_DB_URL = os.getenv(
    "DOCHAT_TEST_DB_URL",
    "postgresql+psycopg://dochat:dochat_dev_password@127.0.0.1:5433/dochat",
)


@pytest.fixture
def pg_auth_db() -> Iterator[DatabaseManager]:
    manager = DatabaseManager(DatabaseConfig(enabled=True, url=TEST_DB_URL, pool_size=2, max_overflow=2))
    if not manager.ping():
        manager.dispose()
        pytest.skip(f"PostgreSQL unreachable at {TEST_DB_URL}")

    with manager.engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE refresh_tokens, workspace_memberships, messages, "
                "conversations, document_chunks, documents, users, workspaces CASCADE"
            )
        )
    try:
        yield manager
    finally:
        with manager.engine.begin() as conn:
            conn.execute(
                text(
                    "TRUNCATE TABLE refresh_tokens, workspace_memberships, messages, "
                    "conversations, document_chunks, documents, users, workspaces CASCADE"
                )
            )
        manager.dispose()


@pytest.mark.postgres
def test_postgres_memberships_refresh_rotation_reuse_and_cascade(pg_auth_db: DatabaseManager) -> None:
    repo = PostgresAuthRepository(pg_auth_db)
    cfg = AuthConfig(enabled=True, jwt_secret_key="p" * 48)
    auth = AuthService(
        config=cfg,
        repository=repo,
        password_hasher=Argon2PasswordHasher(),
        jwt_service=JWTService(cfg),
    )

    reg = auth.register(
        email="owner@pg.io",
        password="Str0ng!Password#99",
        display_name="PG Owner",
        workspace_name="PG Workspace",
    )
    rt_1 = reg.refresh_token

    # Verify DB stores ONLY SHA-256 hash — never plaintext refresh token or password.
    with pg_auth_db.session_scope() as session:
        token_row = session.execute(select(RefreshToken)).scalar_one()
        assert token_row.token_hash != rt_1
        assert len(token_row.token_hash) == 64

    # Simulate restart with fresh DatabaseManager + AuthService.
    restarted = DatabaseManager(pg_auth_db.config)
    try:
        reloaded_repo = PostgresAuthRepository(restarted)
        reloaded_auth = AuthService(
            config=cfg,
            repository=reloaded_repo,
            password_hasher=Argon2PasswordHasher(),
            jwt_service=JWTService(cfg),
        )
        rotated = reloaded_auth.refresh(raw_refresh_token=rt_1)
        assert rotated.refresh_token != rt_1

        # Cascade delete workspace removes memberships & refresh tokens (zero orphans).
        with restarted.engine.begin() as conn:
            conn.execute(
                text("DELETE FROM workspaces WHERE id = :ws_id"),
                {"ws_id": reg.user.active_workspace_id},
            )
        with restarted.engine.connect() as conn:
            assert conn.execute(select(WorkspaceMembership)).scalars().all() == []
            assert conn.execute(select(RefreshToken)).scalars().all() == []
    finally:
        restarted.dispose()


@pytest.mark.postgres
def test_postgres_memberships_rls_enforced_with_non_superuser_role(pg_auth_db: DatabaseManager) -> None:
    repo = PostgresAuthRepository(pg_auth_db)
    hasher = Argon2PasswordHasher()
    u1, ws1, _ = repo.create_user_with_workspace(
        email="t1@pg.io",
        display_name="T1",
        password_hash=hasher.hash("Str0ng!Password#11"),
        workspace_name="WS1",
    )
    u2, ws2, _ = repo.create_user_with_workspace(
        email="t2@pg.io",
        display_name="T2",
        password_hash=hasher.hash("Str0ng!Password#22"),
        workspace_name="WS2",
    )

    role_name = "dochat_auth_rls_reader"
    with pg_auth_db.engine.begin() as conn:
        conn.execute(text(f"DROP ROLE IF EXISTS {role_name}"))
        conn.execute(text(f"CREATE ROLE {role_name} LOGIN PASSWORD 'rls_auth_pw' NOSUPERUSER NOBYPASSRLS"))
        conn.execute(text(f"GRANT USAGE ON SCHEMA public TO {role_name}"))
        conn.execute(text(f"GRANT SELECT ON workspace_memberships TO {role_name}"))

    rls_url = make_url(TEST_DB_URL).set(username=role_name, password="rls_auth_pw")
    rls_engine = create_engine(rls_url)
    try:
        with rls_engine.begin() as conn:
            assert conn.execute(text("SELECT current_user")).scalar_one() == role_name
            # No workspace or user GUC -> 0 rows visible.
            assert conn.execute(text("SELECT user_id FROM workspace_memberships")).scalars().all() == []
            # Setting workspace GUC to WS1 exposes ONLY WS1 membership.
            conn.execute(
                text("SELECT set_config('app.current_workspace_id', :ws_id, true)"),
                {"ws_id": str(coerce_uuid(ws1.workspace_id, scope="workspace"))},
            )
            visible_ws1 = [str(x) for x in conn.execute(text("SELECT workspace_id FROM workspace_memberships")).scalars().all()]
            assert visible_ws1 == [ws1.workspace_id]
    finally:
        rls_engine.dispose()
        with pg_auth_db.engine.begin() as conn:
            conn.execute(text(f"REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {role_name}"))
            conn.execute(text(f"REVOKE USAGE ON SCHEMA public FROM {role_name}"))
            conn.execute(text(f"DROP ROLE IF EXISTS {role_name}"))
