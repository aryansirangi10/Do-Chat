"""Pure conditional-edge routing functions enforcing bounded retries and safe fallbacks."""

from __future__ import annotations

from typing import Literal

from backend.app.agent.state import AgentState
from backend.app.core.config import AgentConfig

GradeRoute = Literal["build_context", "rewrite_query", "final_response"]
GenerationRoute = Literal["validate_grounding", "final_response"]
GroundingRoute = Literal["validate_citations", "generate_answer", "final_response"]
CitationRoute = Literal["final_response", "generate_answer"]


def route_after_analysis(state: AgentState) -> Literal["retrieve", "final_response"]:
    """Skip retrieval cleanly for empty or clearly out-of-scope requests."""
    if not state["question"]:
        return "final_response"
    analysis = state.get("analysis")
    if analysis is not None and analysis.intent == "out_of_scope":
        return "final_response"
    return "retrieve"


def route_after_retrieval(state: AgentState) -> Literal["grade_relevance", "final_response"]:
    """Exit straight to safe fallback if retrieval raised an error."""
    if state.get("retrieval_error"):
        return "final_response"
    return "grade_relevance"


def route_after_grading(state: AgentState, config: AgentConfig) -> GradeRoute:
    """Route to context building, bounded query rewrite, or safe fallback."""
    if state.get("retrieval_error"):
        return "final_response"

    grade = state.get("relevance_grade")
    if grade is not None and grade.is_sufficient and state.get("relevant_chunks"):
        return "build_context"

    if state["retrieval_retries"] < config.max_retrieval_retries:
        return "rewrite_query"

    return "final_response"


def route_after_generation(state: AgentState) -> GenerationRoute:
    """Exit straight to safe fallback if the LLM provider failed during generation."""
    if state.get("generation_error"):
        return "final_response"
    return "validate_grounding"


def route_after_grounding(state: AgentState, config: AgentConfig) -> GroundingRoute:
    """Proceed to citations if grounded, regenerate within budget, or fall back safely."""
    grounding = state.get("grounding")
    if grounding is None or grounding.is_grounded:
        return "validate_citations"

    if state["generation_retries"] < config.max_generation_retries:
        return "generate_answer"

    return "final_response"


def route_after_citations(state: AgentState, config: AgentConfig) -> CitationRoute:
    """Finalize if citations are valid, regenerate within budget, or finalize sanitized fallback."""
    validation = state.get("citation_validation")
    if validation is None or validation.is_valid:
        return "final_response"

    if state["generation_retries"] < config.max_generation_retries:
        return "generate_answer"

    return "final_response"
