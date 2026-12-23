"""Typed LangGraph state definition and safe initializer."""

from __future__ import annotations

from typing import TypedDict

from backend.app.agent.models import (
    AgentResponse,
    AgentTraceEvent,
    Citation,
    CitationValidationResult,
    ConversationState,
    GroundingResult,
    QueryAnalysis,
    RelevanceGrade,
)
from backend.app.rag.models import BuiltContext, MetadataFilter, RetrievedChunk


class AgentState(TypedDict):
    """Single source of truth passed between every node in the LangGraph workflow."""

    # Inputs
    question: str
    workspace_id: str
    filters: MetadataFilter | None
    conversation: ConversationState

    # Query analysis & rewriting
    analysis: QueryAnalysis | None
    active_query: str
    attempted_queries: list[str]
    retrieval_retries: int

    # Retrieval & grading
    retrieved_chunks: list[RetrievedChunk]
    relevant_chunks: list[RetrievedChunk]
    relevance_grade: RelevanceGrade | None
    retrieval_error: str | None

    # Context & generation
    built_context: BuiltContext | None
    draft_answer: str
    generation_retries: int
    regeneration_feedback: str
    generation_error: str | None

    # Verification
    grounding: GroundingResult | None
    citation_validation: CitationValidationResult | None

    # Output & observability
    final_answer: str
    verified_citations: list[Citation]
    used_fallback: bool
    fallback_reason: str | None
    response: AgentResponse | None
    trace: list[AgentTraceEvent]


def create_initial_state(
    question: str,
    *,
    workspace_id: str = "default",
    filters: MetadataFilter | None = None,
    conversation: ConversationState | None = None,
) -> AgentState:
    """Create a fully populated, deterministic initial AgentState."""
    clean_question = (question or "").strip()

    # Always enforce workspace isolation inside the active MetadataFilter.
    if filters is None:
        scoped_filter = MetadataFilter(workspace_id=workspace_id)
    elif filters.workspace_id is None:
        scoped_filter = MetadataFilter(
            workspace_id=workspace_id,
            doc_ids=filters.doc_ids,
            source_filenames=filters.source_filenames,
            page_numbers=filters.page_numbers,
            content_types=filters.content_types,
            custom=dict(filters.custom),
        )
    else:
        scoped_filter = filters

    return AgentState(
        question=clean_question,
        workspace_id=scoped_filter.workspace_id or workspace_id,
        filters=scoped_filter,
        conversation=conversation.model_copy(deep=True) if conversation else ConversationState(),
        analysis=None,
        active_query=clean_question,
        attempted_queries=[],
        retrieval_retries=0,
        retrieved_chunks=[],
        relevant_chunks=[],
        relevance_grade=None,
        retrieval_error=None,
        built_context=None,
        draft_answer="",
        generation_retries=0,
        regeneration_feedback="",
        generation_error=None,
        grounding=None,
        citation_validation=None,
        final_answer="",
        verified_citations=[],
        used_fallback=False,
        fallback_reason=None,
        response=None,
        trace=[],
    )
