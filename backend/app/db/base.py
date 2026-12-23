"""SQLAlchemy 2.0 declarative base, timestamp mixin, and deterministic UUID helper."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import DateTime, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Fixed namespace mapping external string identifiers (e.g. "ws_alpha") into stable UUIDs.
_DOCHAT_UUID_NAMESPACE = uuid.UUID("9f6d72b1-7f4e-4b9f-a9c7-2c5d8f0a4e31")


def coerce_uuid(value: str | uuid.UUID, *, scope: str = "id") -> uuid.UUID:
    """Return *value* as a UUID, deterministically hashing non-UUID strings with *scope*."""
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except ValueError:
        return uuid.uuid5(_DOCHAT_UUID_NAMESPACE, f"{scope}:{value}")


def utc_now() -> datetime:
    return datetime.now(tz=UTC)


class Base(DeclarativeBase):
    """Root declarative base for all DocChat ORM entities."""


class TimestampMixin:
    """UTC created/updated audit timestamps."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        onupdate=utc_now,
        server_default=func.now(),
        nullable=False,
    )
