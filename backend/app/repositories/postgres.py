"""Durable PostgreSQL implementations of Document and Conversation repositories."""

from __future__ import annotations

from sqlalchemy import delete, select

from backend.app.agent.models import ChatMessage, ConversationState
from backend.app.db.base import coerce_uuid, utc_now
from backend.app.db.models import Conversation, Document, Message
from backend.app.db.session import DatabaseManager
from backend.app.repositories.protocols import StoredConversation, StoredDocument


def _to_stored_document(row: Document, *, workspace_key: str, owner_key: str) -> StoredDocument:
    return StoredDocument(
        document_id=row.external_id,
        workspace_id=workspace_key,
        owner_user_id=owner_key,
        filename=row.original_filename,
        sha256=row.sha256,
        size_bytes=row.size_bytes,
        total_pages=row.total_pages,
        chunk_count=row.chunk_count,
        tables_extracted=row.tables_extracted,
        ocr_used=row.ocr_used,
        storage_key=row.storage_key,
        warnings=list(row.warnings_json or []),
        created_at=row.created_at,
    )


def _to_stored_conversation(row: Conversation, *, workspace_key: str, owner_key: str) -> StoredConversation:
    messages = [
        ChatMessage(role=msg.role, content=msg.content)  # type: ignore[arg-type]
        for msg in sorted(row.messages, key=lambda m: m.sequence_no)
    ]
    return StoredConversation(
        conversation_id=row.external_id,
        workspace_id=workspace_key,
        owner_user_id=owner_key,
        title=row.title,
        state=ConversationState(messages=messages, summary=row.summary),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


class PostgresDocumentRepository:
    """Durable, workspace-scoped Document repository backed by PostgreSQL."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def save(self, document: StoredDocument) -> StoredDocument:
        with self._db.session_scope(workspace_id=document.workspace_id) as session:
            workspace = self._db.ensure_workspace(session, document.workspace_id)
            owner = self._db.ensure_user(session, workspace, document.owner_user_id)
            doc_uuid = coerce_uuid(f"{document.workspace_id}:{document.document_id}", scope="document")

            existing = session.execute(
                select(Document).where(
                    Document.workspace_id == workspace.id,
                    Document.external_id == document.document_id,
                )
            ).scalar_one_or_none()

            if existing is None:
                existing = Document(
                    id=doc_uuid,
                    external_id=document.document_id,
                    workspace_id=workspace.id,
                    owner_user_id=owner.id,
                    original_filename=document.filename,
                    storage_key=document.storage_key,
                    sha256=document.sha256,
                    size_bytes=document.size_bytes,
                    total_pages=document.total_pages,
                    chunk_count=document.chunk_count,
                    tables_extracted=document.tables_extracted,
                    ocr_used=document.ocr_used,
                    processing_status="ready",
                    warnings_json=list(document.warnings),
                )
                session.add(existing)
            else:
                existing.owner_user_id = owner.id
                existing.original_filename = document.filename
                existing.storage_key = document.storage_key
                existing.sha256 = document.sha256
                existing.size_bytes = document.size_bytes
                existing.total_pages = document.total_pages
                existing.chunk_count = document.chunk_count
                existing.tables_extracted = document.tables_extracted
                existing.ocr_used = document.ocr_used
                existing.warnings_json = list(document.warnings)
                existing.processing_status = "ready"
                existing.updated_at = utc_now()

            session.flush()
            return _to_stored_document(
                existing,
                workspace_key=document.workspace_id,
                owner_key=document.owner_user_id,
            )

    def get(self, document_id: str, *, workspace_id: str) -> StoredDocument | None:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        with self._db.session_scope(workspace_id=workspace_id) as session:
            row = session.execute(
                select(Document).where(
                    Document.workspace_id == ws_uuid,
                    Document.external_id == document_id,
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            owner_key = row.owner.external_key if row.owner is not None else "unknown"
            return _to_stored_document(row, workspace_key=workspace_id, owner_key=owner_key)

    def find_by_sha256(self, sha256: str, *, workspace_id: str) -> StoredDocument | None:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        with self._db.session_scope(workspace_id=workspace_id) as session:
            row = session.execute(
                select(Document).where(
                    Document.workspace_id == ws_uuid,
                    Document.sha256 == sha256,
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            owner_key = row.owner.external_key if row.owner is not None else "unknown"
            return _to_stored_document(row, workspace_key=workspace_id, owner_key=owner_key)

    def list_by_workspace(self, *, workspace_id: str) -> list[StoredDocument]:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        with self._db.session_scope(workspace_id=workspace_id) as session:
            rows = session.execute(
                select(Document)
                .where(Document.workspace_id == ws_uuid)
                .order_by(Document.created_at.desc())
            ).scalars().all()
            return [
                _to_stored_document(
                    row,
                    workspace_key=workspace_id,
                    owner_key=row.owner.external_key if row.owner is not None else "unknown",
                )
                for row in rows
            ]

    def delete(self, document_id: str, *, workspace_id: str) -> bool:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        with self._db.session_scope(workspace_id=workspace_id) as session:
            # ON DELETE CASCADE removes all associated DocumentChunk rows and embeddings atomically.
            result = session.execute(
                delete(Document).where(
                    Document.workspace_id == ws_uuid,
                    Document.external_id == document_id,
                )
            )
            return bool(result.rowcount and result.rowcount > 0)


class PostgresConversationRepository:
    """Durable, workspace-scoped Conversation and Message repository backed by PostgreSQL."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def save(self, conversation: StoredConversation) -> StoredConversation:
        with self._db.session_scope(workspace_id=conversation.workspace_id) as session:
            workspace = self._db.ensure_workspace(session, conversation.workspace_id)
            owner = self._db.ensure_user(session, workspace, conversation.owner_user_id)
            conv_uuid = coerce_uuid(
                f"{conversation.workspace_id}:{conversation.conversation_id}",
                scope="conversation",
            )

            existing = session.execute(
                select(Conversation).where(
                    Conversation.workspace_id == workspace.id,
                    Conversation.external_id == conversation.conversation_id,
                )
            ).scalar_one_or_none()

            if existing is None:
                existing = Conversation(
                    id=conv_uuid,
                    external_id=conversation.conversation_id,
                    workspace_id=workspace.id,
                    owner_user_id=owner.id,
                    title=conversation.title,
                    summary=conversation.state.summary,
                )
                session.add(existing)
                session.flush()
            else:
                existing.title = conversation.title
                existing.summary = conversation.state.summary
                existing.updated_at = utc_now()
                # Replace ordered message window atomically within the same transaction
                # so compaction/summarization stays strictly consistent with stored turns.
                session.execute(delete(Message).where(Message.conversation_id == existing.id))
                session.flush()

            for seq, msg in enumerate(conversation.state.messages):
                session.add(
                    Message(
                        conversation_id=existing.id,
                        workspace_id=workspace.id,
                        role=msg.role,
                        content=msg.content,
                        sequence_no=seq,
                    )
                )
            session.flush()
            session.refresh(existing)
            return _to_stored_conversation(
                existing,
                workspace_key=conversation.workspace_id,
                owner_key=conversation.owner_user_id,
            )

    def get(self, conversation_id: str, *, workspace_id: str) -> StoredConversation | None:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        with self._db.session_scope(workspace_id=workspace_id) as session:
            row = session.execute(
                select(Conversation).where(
                    Conversation.workspace_id == ws_uuid,
                    Conversation.external_id == conversation_id,
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            owner_key = row.owner.external_key if row.owner is not None else "unknown"
            return _to_stored_conversation(row, workspace_key=workspace_id, owner_key=owner_key)

    def list_by_workspace(self, *, workspace_id: str) -> list[StoredConversation]:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        with self._db.session_scope(workspace_id=workspace_id) as session:
            rows = session.execute(
                select(Conversation)
                .where(Conversation.workspace_id == ws_uuid)
                .order_by(Conversation.updated_at.desc())
            ).scalars().all()
            return [
                _to_stored_conversation(
                    row,
                    workspace_key=workspace_id,
                    owner_key=row.owner.external_key if row.owner is not None else "unknown",
                )
                for row in rows
            ]

    def delete(self, conversation_id: str, *, workspace_id: str) -> bool:
        ws_uuid = coerce_uuid(workspace_id, scope="workspace")
        with self._db.session_scope(workspace_id=workspace_id) as session:
            result = session.execute(
                delete(Conversation).where(
                    Conversation.workspace_id == ws_uuid,
                    Conversation.external_id == conversation_id,
                )
            )
            return bool(result.rowcount and result.rowcount > 0)
