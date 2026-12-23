"""Typed Pydantic schemas for Stage 3 LangGraph agent inputs, checks, traces, and outputs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.app.rag.models import RetrievedChunk

QueryIntent = Literal["qa", "followup", "compare", "summarize", "out_of_scope"]
MessageRole = Literal["user", "assistant"]


class ChatMessage(BaseModel):
    """Single conversation turn stored in bounded memory."""

    role: MessageRole
    content: str = Field(min_length=1)


class ConversationState(BaseModel):
    """Rolling conversation window with optional summary of older turns."""

    messages: list[ChatMessage] = Field(default_factory=list)
    summary: str = ""


class Citation(BaseModel):
    """Verified source-level citation tied directly to a retrieved chunk."""

    source_filename: str
    page_number: int = Field(ge=1)
    chunk_id: str | None = None
    content_type: str = "text"


class QueryAnalysis(BaseModel):
    """Structured output produced by ``analyze_query``."""

    intent: QueryIntent = "qa"
    standalone_query: str = ""
    uses_conversation_context: bool = False
    target_documents: list[str] = Field(default_factory=list)
    sub_queries: list[str] = Field(default_factory=list)
    rationale: str = ""


class RelevanceGrade(BaseModel):
    """Structured output produced by ``grade_relevance``."""

    is_sufficient: bool = False
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    rationale: str = ""
    grading_failed: bool = False


class GroundingResult(BaseModel):
    """Structured output produced by ``validate_grounding``."""

    is_grounded: bool = False
    unsupported_claims: list[str] = Field(default_factory=list)
    feedback: str = ""
    validation_failed: bool = False


class CitationValidationResult(BaseModel):
    """Deterministic citation verification result produced by ``validate_citations``."""

    is_valid: bool = False
    cited_sources: list[Citation] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    missing_citations: bool = False
    feedback: str = ""


class AgentTraceEvent(BaseModel):
    """Structured per-node trace record (never contains API keys or raw doc dumps)."""

    node: str
    status: Literal["ok", "retry", "fallback", "error", "skipped"] = "ok"
    latency_ms: float = Field(ge=0.0, default=0.0)
    details: dict[str, Any] = Field(default_factory=dict)


class AgentResponse(BaseModel):
    """Final typed response returned by the LangGraph workflow."""

    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    intent: QueryIntent = "qa"
    used_fallback: bool = False
    fallback_reason: str | None = None
    retrieval_retries: int = 0
    generation_retries: int = 0
    attempted_queries: list[str] = Field(default_factory=list)
    grounding: GroundingResult | None = None
    citation_validation: CitationValidationResult | None = None
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list, repr=False)
    trace: list[AgentTraceEvent] = Field(default_factory=list)
    conversation: ConversationState = Field(default_factory=ConversationState)

    model_config = {"arbitrary_types_allowed": True}
