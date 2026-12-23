"""Chat, comparison, summarization, and citation API schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CitationSchema(BaseModel):
    """Verified source citation bound to an actual retrieved chunk."""

    source_filename: str = Field(examples=["q2_earnings_report.pdf"])
    page_number: int = Field(ge=1, examples=[3])
    chunk_id: str | None = Field(default=None, examples=["a1b2c3d4e5f60718:p3:c0"])
    content_type: str = Field(default="text", examples=["text"])


class GroundingSchema(BaseModel):
    """Grounding verification outcome."""

    is_grounded: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    validation_failed: bool = False


class CitationValidationSchema(BaseModel):
    """Citation verification outcome."""

    is_valid: bool
    invalid_citations: list[str] = Field(default_factory=list)
    missing_citations: bool = False


class TraceEventSchema(BaseModel):
    """Lightweight node execution trace entry for debugging views."""

    node: str
    status: Literal["ok", "retry", "fallback", "error", "skipped"]
    latency_ms: float = Field(ge=0.0)
    details: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    """Question request scoped implicitly to the authenticated caller's workspace."""

    question: str = Field(min_length=1, max_length=4000, examples=["What was Q2 revenue?"])
    conversation_id: str | None = Field(default=None, max_length=64)
    document_ids: list[str] | None = Field(
        default=None,
        max_length=50,
        description="Optional filter restricting retrieval to specific document IDs in the caller's workspace.",
    )
    include_trace: bool = Field(
        default=False,
        description="Include per-node LangGraph execution trace metadata (no raw document contents).",
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "What was Q2 revenue and operating margin?",
                "conversation_id": None,
                "document_ids": None,
                "include_trace": True,
            }
        }
    }


class CompareRequest(BaseModel):
    """Multi-document comparison request."""

    document_ids: list[str] = Field(min_length=2, max_length=10)
    aspect: str = Field(
        default="key findings, metrics, and differences",
        min_length=3,
        max_length=500,
    )
    conversation_id: str | None = Field(default=None, max_length=64)
    include_trace: bool = False

    model_config = {
        "json_schema_extra": {
            "example": {
                "document_ids": ["doc_q1_id", "doc_q2_id"],
                "aspect": "revenue growth and security investments",
                "include_trace": False,
            }
        }
    }


class SummarizeRequest(BaseModel):
    """Document summarization request."""

    document_ids: list[str] | None = Field(default=None, max_length=20)
    focus: str = Field(
        default="key findings, figures, and conclusions",
        min_length=3,
        max_length=500,
    )
    conversation_id: str | None = Field(default=None, max_length=64)
    include_trace: bool = False

    model_config = {
        "json_schema_extra": {
            "example": {
                "document_ids": ["a1b2c3d4e5f60718"],
                "focus": "executive highlights and risks",
                "include_trace": False,
            }
        }
    }


class ChatResponse(BaseModel):
    """Validated final response returned by chat, compare, and summarize endpoints."""

    conversation_id: str
    question: str
    answer: str
    citations: list[CitationSchema] = Field(default_factory=list)
    intent: Literal["qa", "followup", "compare", "summarize", "out_of_scope"]
    used_fallback: bool = False
    fallback_reason: str | None = None
    retrieval_retries: int = 0
    generation_retries: int = 0
    grounding: GroundingSchema | None = None
    citation_validation: CitationValidationSchema | None = None
    trace: list[TraceEventSchema] | None = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "conversation_id": "conv_1a2b3c4d5e6f",
                "question": "What was Q2 revenue?",
                "answer": "Quarterly revenue reached 145 million in Q2 [q2_earnings_report.pdf, p. 3].",
                "citations": [
                    {
                        "source_filename": "q2_earnings_report.pdf",
                        "page_number": 3,
                        "chunk_id": "a1b2c3d4e5f60718:p3:c0",
                        "content_type": "text",
                    }
                ],
                "intent": "qa",
                "used_fallback": False,
                "fallback_reason": None,
                "retrieval_retries": 0,
                "generation_retries": 0,
                "grounding": {"is_grounded": True, "unsupported_claims": [], "validation_failed": False},
                "citation_validation": {"is_valid": True, "invalid_citations": [], "missing_citations": False},
                "trace": None,
            }
        }
    }
