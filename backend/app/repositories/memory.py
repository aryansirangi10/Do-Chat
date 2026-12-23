"""Temporary, non-durable in-memory repositories for Stage 4 development and tests.

NOTE: These stores lose all data on process restart and are NOT intended for multi-worker
production deployment. Stage 5 replaces them with SQLAlchemy + PostgreSQL + pgvector
behind the exact same ``DocumentRepositoryProtocol`` and ``ConversationRepositoryProtocol``.
"""

from __future__ import annotations

import threading
from copy import deepcopy

from backend.app.repositories.protocols import StoredConversation, StoredDocument, utc_now


class InMemoryDocumentRepository:
    """Thread-safe non-durable document store enforcing strict workspace isolation."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], StoredDocument] = {}
        self._lock = threading.Lock()

    def save(self, document: StoredDocument) -> StoredDocument:
        with self._lock:
            key = (document.workspace_id, document.document_id)
            self._records[key] = deepcopy(document)
            return deepcopy(document)

    def get(self, document_id: str, *, workspace_id: str) -> StoredDocument | None:
        with self._lock:
            rec = self._records.get((workspace_id, document_id))
            return deepcopy(rec) if rec is not None else None

    def find_by_sha256(self, sha256: str, *, workspace_id: str) -> StoredDocument | None:
        with self._lock:
            for (ws_id, _), rec in self._records.items():
                if ws_id == workspace_id and rec.sha256 == sha256:
                    return deepcopy(rec)
            return None

    def list_by_workspace(self, *, workspace_id: str) -> list[StoredDocument]:
        with self._lock:
            items = [
                deepcopy(rec)
                for (ws_id, _), rec in self._records.items()
                if ws_id == workspace_id
            ]
        items.sort(key=lambda d: d.created_at, reverse=True)
        return items

    def delete(self, document_id: str, *, workspace_id: str) -> bool:
        with self._lock:
            key = (workspace_id, document_id)
            if key not in self._records:
                return False
            del self._records[key]
            return True


class InMemoryConversationRepository:
    """Thread-safe non-durable conversation store enforcing strict workspace isolation."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], StoredConversation] = {}
        self._lock = threading.Lock()

    def save(self, conversation: StoredConversation) -> StoredConversation:
        with self._lock:
            conversation.updated_at = utc_now()
            key = (conversation.workspace_id, conversation.conversation_id)
            self._records[key] = deepcopy(conversation)
            return deepcopy(conversation)

    def get(self, conversation_id: str, *, workspace_id: str) -> StoredConversation | None:
        with self._lock:
            rec = self._records.get((workspace_id, conversation_id))
            return deepcopy(rec) if rec is not None else None

    def list_by_workspace(self, *, workspace_id: str) -> list[StoredConversation]:
        with self._lock:
            items = [
                deepcopy(rec)
                for (ws_id, _), rec in self._records.items()
                if ws_id == workspace_id
            ]
        items.sort(key=lambda c: c.updated_at, reverse=True)
        return items

    def delete(self, conversation_id: str, *, workspace_id: str) -> bool:
        with self._lock:
            key = (workspace_id, conversation_id)
            if key not in self._records:
                return False
            del self._records[key]
            return True
