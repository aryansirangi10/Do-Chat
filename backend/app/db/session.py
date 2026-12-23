"""Database engine management, pooling, health checks, and transaction-scoped RLS context."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from backend.app.core.config import DatabaseConfig
from backend.app.core.exceptions import DatabaseError
from backend.app.core.logging import get_logger
from backend.app.db.base import coerce_uuid
from backend.app.db.models import User, Workspace

logger = get_logger(__name__)


class DatabaseManager:
    """Manages a pooled SQLAlchemy 2.0 engine and safe transactional sessions."""

    def __init__(self, config: DatabaseConfig) -> None:
        self._config = config
        self._engine: Engine = create_engine(
            config.url,
            pool_pre_ping=True,
            pool_size=config.pool_size,
            max_overflow=config.max_overflow,
            pool_timeout=config.pool_timeout_seconds,
            pool_recycle=config.pool_recycle_seconds,
            echo=config.echo_sql,
        )
        self._session_factory = sessionmaker(
            bind=self._engine,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

    @property
    def config(self) -> DatabaseConfig:
        return self._config

    @property
    def engine(self) -> Engine:
        return self._engine

    def ping(self) -> bool:
        """Verify PostgreSQL connectivity safely without leaking connection strings."""
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as exc:
            logger.warning("Database health ping failed", extra={"error_type": type(exc).__name__})
            return False

    @contextmanager
    def session_scope(
        self,
        *,
        workspace_id: str | uuid.UUID | None = None,
        user_id: str | uuid.UUID | None = None,
    ) -> Iterator[Session]:
        """Yield a transactional SQLAlchemy Session with optional RLS workspace/user context."""
        session = self._session_factory()
        try:
            if self._config.enable_rls_context:
                if workspace_id is not None:
                    ws_uuid = coerce_uuid(workspace_id, scope="workspace")
                    # Transaction-local GUC used by PostgreSQL Row-Level Security policies.
                    session.execute(
                        text("SELECT set_config('app.current_workspace_id', :ws_id, true)"),
                        {"ws_id": str(ws_uuid)},
                    )
                if user_id is not None:
                    u_uuid = coerce_uuid(user_id, scope="user")
                    session.execute(
                        text("SELECT set_config('app.current_user_id', :u_id, true)"),
                        {"u_id": str(u_uuid)},
                    )
            yield session
            session.commit()
        except DatabaseError:
            session.rollback()
            raise
        except SQLAlchemyError as exc:
            session.rollback()
            logger.error("Database transaction rolled back", extra={"error_type": type(exc).__name__})
            raise DatabaseError(
                f"Database operation failed ({type(exc).__name__}).",
                public_message="A database operation failed.",
            ) from exc
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def ensure_workspace(self, session: Session, workspace_key: str) -> Workspace:
        """Get or create a Workspace row matching *workspace_key*."""
        ws_id = coerce_uuid(workspace_key, scope="workspace")
        ws = session.get(Workspace, ws_id)
        if ws is None:
            ws = Workspace(id=ws_id, external_key=workspace_key, name=workspace_key)
            session.add(ws)
            session.flush()
        return ws

    def ensure_user(self, session: Session, workspace: Workspace, user_key: str) -> User:
        """Get or create a User row matching a real authenticated user UUID/key or scoped placeholder."""
        try:
            direct_uuid = uuid.UUID(user_key)
        except ValueError:
            direct_uuid = None
        if direct_uuid is not None:
            user = session.get(User, direct_uuid)
            if user is not None:
                return user

        existing_by_key = session.execute(
            select(User).where(
                User.workspace_id == workspace.id,
                User.external_key == user_key,
            )
        ).scalar_one_or_none()
        if existing_by_key is not None:
            return existing_by_key

        user_id = coerce_uuid(f"{workspace.external_key}:{user_key}", scope="user")
        user = session.get(User, user_id)
        if user is None:
            user = User(
                id=user_id,
                workspace_id=workspace.id,
                external_key=user_key,
                role="member",
            )
            session.add(user)
            session.flush()
        return user

    def dispose(self) -> None:
        """Gracefully close pooled connections during application shutdown."""
        self._engine.dispose()
        logger.info("Database connection pool disposed")
