"""Repository abstractions (swapped for PostgreSQL + pgvector in Stage 5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

from backend.app.agent.models import ConversationState


def utc_now() -> datetime:
    return datetime.now(tz=UTC)


@dataclass(slots=True)
class StoredDocument:
    """Persisted metadata record for an indexed PDF scoped strictly to a workspace."""

    document_id: str
    workspace_id: str
    owner_user_id: str
    filename: str
    sha256: str
    size_bytes: int
    total_pages: int
    chunk_count: int
    tables_extracted: int = 0
    ocr_used: bool = False
    storage_key: str | None = None
    warnings: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class StoredConversation:
    """Persisted conversation record scoped strictly to a workspace."""

    conversation_id: str
    workspace_id: str
    owner_user_id: str
    title: str
    state: ConversationState = field(default_factory=ConversationState)
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)


@runtime_checkable
class DocumentRepositoryProtocol(Protocol):
    """Replaceable document metadata persistence contract (PostgreSQL in Stage 5)."""

    def save(self, document: StoredDocument) -> StoredDocument: ...

    def get(self, document_id: str, *, workspace_id: str) -> StoredDocument | None: ...

    def find_by_sha256(self, sha256: str, *, workspace_id: str) -> StoredDocument | None: ...

    def list_by_workspace(self, *, workspace_id: str) -> list[StoredDocument]: ...

    def delete(self, document_id: str, *, workspace_id: str) -> bool: ...


@runtime_checkable
class ConversationRepositoryProtocol(Protocol):
    """Replaceable conversation history persistence contract (PostgreSQL in Stage 5)."""

    def save(self, conversation: StoredConversation) -> StoredConversation: ...

    def get(self, conversation_id: str, *, workspace_id: str) -> StoredConversation | None: ...

    def list_by_workspace(self, *, workspace_id: str) -> list[StoredConversation]: ...

    def delete(self, conversation_id: str, *, workspace_id: str) -> bool: ...
