"""Unit tests for Stage 3 agent state, citations, routing, memory, prompts, and lazy LLM."""

from __future__ import annotations

import json

import pytest

from backend.app.agent.citations import (
    extract_citations,
    is_refusal_answer,
    strip_invalid_citations,
    validate_answer_citations,
)
from backend.app.agent.llm import GeminiLLMProvider, extract_json_object
from backend.app.agent.memory import ConversationMemory
from backend.app.agent.models import (
    ChatMessage,
    ConversationState,
    GroundingResult,
    QueryAnalysis,
    RelevanceGrade,
)
from backend.app.agent.routing import (
    route_after_analysis,
    route_after_citations,
    route_after_generation,
    route_after_grading,
    route_after_grounding,
    route_after_retrieval,
)
from backend.app.agent.state import create_initial_state
from backend.app.core.config import AgentConfig
from backend.app.core.exceptions import LLMProviderError
from backend.app.rag.models import ChunkDocument, MetadataFilter, RetrievedChunk


class _ScriptedLLM:
    def __init__(self, responses: list[str] | None = None, *, fail_with: Exception | None = None) -> None:
        self._responses = list(responses or [])
        self._fail_with = fail_with
        self.calls: list[tuple[str, str]] = []

    @property
    def model_name(self) -> str:
        return "mock-gemini-2.5-flash"

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if self._fail_with is not None:
            raise self._fail_with
        if not self._responses:
            raise RuntimeError("No scripted response left.")
        return self._responses.pop(0)

    def stream(self, *, system_prompt: str, user_prompt: str):
        yield self.generate(system_prompt=system_prompt, user_prompt=user_prompt)


def _make_hit(chunk_id: str, filename: str, page: int, content: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=ChunkDocument(
            chunk_id=chunk_id,
            doc_id=chunk_id.split(":")[0],
            content=content,
            source_filename=filename,
            page_number=page,
            chunk_index=0,
        ),
        score=0.85,
        retriever="hybrid_rrf",
        rank=1,
    )


def test_create_initial_state_enforces_workspace_scope() -> None:
    state = create_initial_state("  What is revenue?  ", workspace_id="ws_secure")
    assert state["question"] == "What is revenue?"
    assert state["active_query"] == "What is revenue?"
    assert state["workspace_id"] == "ws_secure"
    assert state["filters"] is not None
    assert state["filters"].workspace_id == "ws_secure"
    assert state["retrieval_retries"] == 0
    assert state["generation_retries"] == 0

    custom_filter = MetadataFilter(source_filenames=frozenset({"report.pdf"}))
    scoped = create_initial_state("Summary", workspace_id="ws_secure", filters=custom_filter)
    assert scoped["filters"] is not None
    assert scoped["filters"].workspace_id == "ws_secure"
    assert scoped["filters"].source_filenames == frozenset({"report.pdf"})


def test_extract_json_object_handles_fences_and_noise() -> None:
    raw = '```json\n{"intent": "qa", "standalone_query": "test"}\n```'
    assert extract_json_object(raw) == {"intent": "qa", "standalone_query": "test"}

    noisy = 'Here is the result: {"is_grounded": true, "unsupported_claims": []}'
    assert extract_json_object(noisy)["is_grounded"] is True

    with pytest.raises(ValueError):
        extract_json_object("plain non-json text")


def test_citation_validation_accepts_valid_and_rejects_fabricated_or_missing() -> None:
    hits = [
        _make_hit("d1:p2:c0", "q2_report.pdf", 2, "Revenue reached 145M in Q2."),
        _make_hit("d2:p4:c0", "policy.pdf", 4, "Retention is 365 days."),
    ]

    valid = validate_answer_citations(
        "Revenue reached 145M [q2_report.pdf, p. 2] with 365-day retention [policy.pdf, p. 4].",
        hits,
    )
    assert valid.is_valid is True
    assert [(c.source_filename, c.page_number) for c in valid.cited_sources] == [
        ("q2_report.pdf", 2),
        ("policy.pdf", 4),
    ]

    # Wrong page number must fail.
    wrong_page = validate_answer_citations("Revenue was 145M [q2_report.pdf, p. 99].", hits)
    assert wrong_page.is_valid is False
    assert wrong_page.invalid_citations == ["[q2_report.pdf, p. 99]"]

    # Fabricated filename must fail.
    fake_file = validate_answer_citations("Revenue was 145M [invented.pdf, p. 2].", hits)
    assert fake_file.is_valid is False
    assert fake_file.invalid_citations == ["[invented.pdf, p. 2]"]

    # Missing citation on non-refusal answer must fail when required.
    missing = validate_answer_citations("Revenue was 145M in Q2.", hits, require_citations=True)
    assert missing.is_valid is False
    assert missing.missing_citations is True

    # Explicit refusal without citations is allowed.
    refusal = "The uploaded documents do not contain enough information to answer this question."
    assert is_refusal_answer(refusal) is True
    assert validate_answer_citations(refusal, hits, require_citations=True).is_valid is True


def test_strip_invalid_citations_and_extract() -> None:
    text = "Growth rose 21% [real.pdf, p. 1] and margins expanded [fake.pdf, p. 9]."
    assert len(extract_citations(text)) == 2
    cleaned = strip_invalid_citations(text, ["[fake.pdf, p. 9]"])
    assert "[fake.pdf, p. 9]" not in cleaned
    assert "[real.pdf, p. 1]" in cleaned


def test_conditional_routing_functions() -> None:
    cfg = AgentConfig(max_retrieval_retries=2, max_generation_retries=1)
    state = create_initial_state("What is OAuth?")

    state["analysis"] = QueryAnalysis(intent="out_of_scope")
    assert route_after_analysis(state) == "final_response"
    state["analysis"] = QueryAnalysis(intent="qa")
    assert route_after_analysis(state) == "retrieve"

    state["relevant_chunks"] = [_make_hit("d1:p1:c0", "a.pdf", 1, "OAuth")]
    state["relevance_grade"] = RelevanceGrade(is_sufficient=True, relevant_chunk_ids=["d1:p1:c0"])
    assert route_after_grading(state, cfg) == "build_context"

    state["relevance_grade"] = RelevanceGrade(is_sufficient=False)
    state["retrieval_retries"] = 1
    assert route_after_grading(state, cfg) == "rewrite_query"
    state["retrieval_retries"] = 2
    assert route_after_grading(state, cfg) == "final_response"

    state["retrieval_error"] = "RETRIEVAL_ERROR"
    assert route_after_retrieval(state) == "final_response"
    assert route_after_grading(state, cfg) == "final_response"
    state["retrieval_error"] = None
    assert route_after_retrieval(state) == "grade_relevance"

    state["generation_error"] = "LLM_CALL_FAILED"
    assert route_after_generation(state) == "final_response"
    state["generation_error"] = None
    assert route_after_generation(state) == "validate_grounding"

    state["grounding"] = GroundingResult(is_grounded=False)
    state["generation_retries"] = 0
    assert route_after_grounding(state, cfg) == "generate_answer"
    state["generation_retries"] = 1
    assert route_after_grounding(state, cfg) == "final_response"

    state["citation_validation"] = validate_answer_citations("No cite", state["relevant_chunks"])
    state["generation_retries"] = 0
    assert route_after_citations(state, cfg) == "generate_answer"
    state["generation_retries"] = 1
    assert route_after_citations(state, cfg) == "final_response"


def test_conversation_memory_compacts_and_summarizes() -> None:
    cfg = AgentConfig(memory_max_messages=4, memory_keep_recent=2)
    llm = _ScriptedLLM([json.dumps({"note": "ignored"})])
    memory = ConversationMemory(cfg, llm=llm)

    conv = ConversationState()
    conv = memory.append_turn(conv, user_question="Q1 about OAuth2", assistant_answer="A1 uses PKCE.")
    conv = memory.append_turn(conv, user_question="Q2 about tokens", assistant_answer="A2 expires in 1h.")
    assert len(conv.messages) == 4
    assert conv.summary == ""

    conv = memory.append_turn(conv, user_question="Q3 about MFA", assistant_answer="A3 requires TOTP.")
    assert len(conv.messages) == 2
    assert conv.messages[0].content == "Q3 about MFA"
    assert conv.summary != ""
    assert len(llm.calls) == 1

    # Unrelated standalone query must NOT receive prior history.
    assert memory.format_for_answer(conv, uses_conversation_context=False) == ""
    assert "Q3 about MFA" in memory.format_for_answer(conv, uses_conversation_context=True)


def test_conversation_memory_extractive_fallback_on_llm_error() -> None:
    cfg = AgentConfig(memory_max_messages=2, memory_keep_recent=1)
    llm = _ScriptedLLM(fail_with=LLMProviderError("boom"))
    memory = ConversationMemory(cfg, llm=llm)

    conv = ConversationState(messages=[ChatMessage(role="user", content="Earlier Q about ISO-27001")])
    compacted = memory.append_turn(conv, user_question="New Q", assistant_answer="New A")
    assert len(compacted.messages) == 1
    assert "ISO-27001" in compacted.summary


def test_gemini_provider_is_lazy_and_hides_missing_key(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("DOCHAT_AGENT_GOOGLE_API_KEY", raising=False)

    provider = GeminiLLMProvider(AgentConfig(google_api_key=None))
    assert provider.is_loaded is False

    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate(system_prompt="sys", user_prompt="hello")
    assert exc_info.value.code == "LLM_API_KEY_MISSING"
    assert "AIza" not in exc_info.value.to_safe_dict()["message"]
