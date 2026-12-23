"""Chat, comparison, summarization, and conversation service reusing Stage 3 LangGraph."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

from backend.app.agent.graph import AgentWorkflow
from backend.app.agent.models import AgentResponse, ConversationState
from backend.app.core.exceptions import NotFoundError
from backend.app.core.logging import get_logger
from backend.app.core.security import AuthContext
from backend.app.rag.models import MetadataFilter
from backend.app.repositories.protocols import (
    ConversationRepositoryProtocol,
    DocumentRepositoryProtocol,
    StoredConversation,
)
from backend.app.schemas.chat import (
    ChatResponse,
    CitationSchema,
    CitationValidationSchema,
    GroundingSchema,
    TraceEventSchema,
)

logger = get_logger(__name__)


def _new_conversation_id() -> str:
    return f"conv_{uuid.uuid4().hex[:12]}"


def _title_from_question(question: str) -> str:
    clean = " ".join(question.split())
    return clean if len(clean) <= 64 else clean[:61].rstrip() + "..."


def to_chat_response(
    response: AgentResponse,
    *,
    conversation_id: str,
    include_trace: bool = False,
) -> ChatResponse:
    """Map Stage 3 AgentResponse to the public REST ChatResponse schema."""
    citations = [
        CitationSchema(
            source_filename=c.source_filename,
            page_number=c.page_number,
            chunk_id=c.chunk_id,
            content_type=c.content_type,
        )
        for c in response.citations
    ]
    grounding = (
        GroundingSchema(
            is_grounded=response.grounding.is_grounded,
            unsupported_claims=list(response.grounding.unsupported_claims),
            validation_failed=response.grounding.validation_failed,
        )
        if response.grounding is not None
        else None
    )
    citation_validation = (
        CitationValidationSchema(
            is_valid=response.citation_validation.is_valid,
            invalid_citations=list(response.citation_validation.invalid_citations),
            missing_citations=response.citation_validation.missing_citations,
        )
        if response.citation_validation is not None
        else None
    )
    trace = (
        [
            TraceEventSchema(
                node=event.node,
                status=event.status,
                latency_ms=event.latency_ms,
                details=event.details,
            )
            for event in response.trace
        ]
        if include_trace
        else None
    )
    return ChatResponse(
        conversation_id=conversation_id,
        question=response.question,
        answer=response.answer,
        citations=citations,
        intent=response.intent,
        used_fallback=response.used_fallback,
        fallback_reason=response.fallback_reason,
        retrieval_retries=response.retrieval_retries,
        generation_retries=response.generation_retries,
        grounding=grounding,
        citation_validation=citation_validation,
        trace=trace,
    )


class ChatService:
    """Orchestrates workspace-scoped QA, comparison, summarization, and conversation history."""

    def __init__(
        self,
        *,
        workflow: AgentWorkflow,
        conversation_repository: ConversationRepositoryProtocol,
        document_repository: DocumentRepositoryProtocol,
    ) -> None:
        self._workflow = workflow
        self._conversations = conversation_repository
        self._documents = document_repository

    def _validate_document_ids(self, document_ids: list[str] | None, *, auth: AuthContext) -> frozenset[str] | None:
        if not document_ids:
            return None
        unique_ids = list(dict.fromkeys(doc_id.strip() for doc_id in document_ids if doc_id.strip()))
        for doc_id in unique_ids:
            if self._documents.get(doc_id, workspace_id=auth.workspace_id) is None:
                raise NotFoundError(
                    f"Referenced document '{doc_id}' not found in workspace '{auth.workspace_id}'.",
                    public_message="One or more referenced documents were not found.",
                    code="DOCUMENT_NOT_FOUND",
                )
        return frozenset(unique_ids) if unique_ids else None

    def _load_or_create_conversation(
        self,
        conversation_id: str | None,
        *,
        auth: AuthContext,
        initial_title: str,
    ) -> StoredConversation:
        if conversation_id:
            existing = self._conversations.get(conversation_id, workspace_id=auth.workspace_id)
            if existing is None:
                raise NotFoundError(
                    f"Conversation '{conversation_id}' not found in workspace '{auth.workspace_id}'.",
                    public_message="The requested conversation was not found.",
                    code="CONVERSATION_NOT_FOUND",
                )
            return existing
        return StoredConversation(
            conversation_id=_new_conversation_id(),
            workspace_id=auth.workspace_id,
            owner_user_id=auth.user_id,
            title=_title_from_question(initial_title),
            state=ConversationState(),
        )

    def _persist_conversation(
        self,
        record: StoredConversation,
        updated_state: ConversationState,
    ) -> StoredConversation:
        record.state = updated_state
        return self._conversations.save(record)

    def ask(
        self,
        *,
        question: str,
        auth: AuthContext,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
        include_trace: bool = False,
    ) -> ChatResponse:
        doc_filter_ids = self._validate_document_ids(document_ids, auth=auth)
        conv = self._load_or_create_conversation(conversation_id, auth=auth, initial_title=question)
        scoped_filter = MetadataFilter(workspace_id=auth.workspace_id, doc_ids=doc_filter_ids)

        agent_response = self._workflow.invoke(
            question,
            workspace_id=auth.workspace_id,
            filters=scoped_filter,
            conversation=conv.state,
        )
        self._persist_conversation(conv, agent_response.conversation)
        return to_chat_response(
            agent_response,
            conversation_id=conv.conversation_id,
            include_trace=include_trace,
        )

    def stream_ask(
        self,
        *,
        question: str,
        auth: AuthContext,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
    ) -> tuple[StoredConversation, Iterator[dict[str, Any]]]:
        """Prepare workspace-scoped streaming iterator emitting verified output only after checks."""
        doc_filter_ids = self._validate_document_ids(document_ids, auth=auth)
        conv = self._load_or_create_conversation(conversation_id, auth=auth, initial_title=question)
        scoped_filter = MetadataFilter(workspace_id=auth.workspace_id, doc_ids=doc_filter_ids)
        iterator = self._workflow.stream_events(
            question,
            workspace_id=auth.workspace_id,
            filters=scoped_filter,
            conversation=conv.state,
        )
        return conv, iterator

    def save_stream_conversation(
        self,
        conversation: StoredConversation,
        updated_state: ConversationState,
    ) -> None:
        self._persist_conversation(conversation, updated_state)

    def compare(
        self,
        *,
        document_ids: list[str],
        aspect: str,
        auth: AuthContext,
        conversation_id: str | None = None,
        include_trace: bool = False,
    ) -> ChatResponse:
        doc_filter_ids = self._validate_document_ids(document_ids, auth=auth)
        assert doc_filter_ids is not None
        conv = self._load_or_create_conversation(
            conversation_id,
            auth=auth,
            initial_title=f"Compare documents: {aspect}",
        )
        agent_response = self._workflow.compare_documents(
            sorted(doc_filter_ids),
            aspect=aspect,
            workspace_id=auth.workspace_id,
            by_doc_id=True,
            conversation=conv.state,
        )
        self._persist_conversation(conv, agent_response.conversation)
        return to_chat_response(
            agent_response,
            conversation_id=conv.conversation_id,
            include_trace=include_trace,
        )

    def summarize(
        self,
        *,
        document_ids: list[str] | None,
        focus: str,
        auth: AuthContext,
        conversation_id: str | None = None,
        include_trace: bool = False,
    ) -> ChatResponse:
        doc_filter_ids = self._validate_document_ids(document_ids, auth=auth)
        conv = self._load_or_create_conversation(
            conversation_id,
            auth=auth,
            initial_title=f"Summarize: {focus}",
        )
        agent_response = self._workflow.summarize_documents(
            sorted(doc_filter_ids) if doc_filter_ids else None,
            focus=focus,
            workspace_id=auth.workspace_id,
            by_doc_id=bool(doc_filter_ids),
            conversation=conv.state,
        )
        self._persist_conversation(conv, agent_response.conversation)
        return to_chat_response(
            agent_response,
            conversation_id=conv.conversation_id,
            include_trace=include_trace,
        )

    def list_conversations(self, *, auth: AuthContext) -> list[StoredConversation]:
        return self._conversations.list_by_workspace(workspace_id=auth.workspace_id)

    def get_conversation(self, conversation_id: str, *, auth: AuthContext) -> StoredConversation:
        record = self._conversations.get(conversation_id, workspace_id=auth.workspace_id)
        if record is None:
            raise NotFoundError(
                f"Conversation '{conversation_id}' not found in workspace '{auth.workspace_id}'.",
                public_message="The requested conversation was not found.",
                code="CONVERSATION_NOT_FOUND",
            )
        return record

    def delete_conversation(self, conversation_id: str, *, auth: AuthContext) -> None:
        if not self._conversations.delete(conversation_id, workspace_id=auth.workspace_id):
            raise NotFoundError(
                f"Conversation '{conversation_id}' not found in workspace '{auth.workspace_id}'.",
                public_message="The requested conversation was not found.",
                code="CONVERSATION_NOT_FOUND",
            )
        logger.info(
            "Conversation deleted",
            extra={"conversation_id": conversation_id, "workspace_id": auth.workspace_id},
        )
