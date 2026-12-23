"""Integration tests running the full compiled LangGraph workflow with Stage 2 retrieval."""

from __future__ import annotations

import json
from collections.abc import Iterator

from backend.app.agent.graph import AgentWorkflow
from backend.app.agent.models import ChatMessage, ConversationState
from backend.app.core.config import AgentConfig, RAGConfig
from backend.app.core.exceptions import LLMProviderError, RetrievalError
from backend.app.rag.bm25 import BM25Retriever
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.hybrid import HybridRetriever
from backend.app.rag.models import ChunkDocument, MetadataFilter
from backend.app.rag.vector_store import FAISSVectorStore
from tests.conftest import FakeEmbeddingProvider


class MockLLM:
    """Deterministic scripted LLM recording every system/user prompt."""

    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)
        self.prompts: list[tuple[str, str]] = []

    @property
    def model_name(self) -> str:
        return "mock-gemini-2.5-flash"

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append((system_prompt, user_prompt))
        if not self._responses:
            raise AssertionError("MockLLM ran out of scripted responses.")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def stream(self, *, system_prompt: str, user_prompt: str) -> Iterator[str]:
        yield self.generate(system_prompt=system_prompt, user_prompt=user_prompt)


def _build_workflow(
    chunks: list[ChunkDocument],
    llm: MockLLM,
    *,
    agent_config: AgentConfig | None = None,
) -> tuple[AgentWorkflow, HybridRetriever]:
    embedder = FakeEmbeddingProvider()
    vector_store = FAISSVectorStore(embedder)
    bm25 = BM25Retriever()
    retriever = HybridRetriever(
        vector_store,
        bm25,
        config=RAGConfig(enable_reranking=False, final_top_k=5),
    )
    if chunks:
        retriever.index_documents(chunks)
    context_builder = ContextBuilder(RAGConfig(max_context_tokens=2000))
    workflow = AgentWorkflow(
        retriever=retriever,
        context_builder=context_builder,
        llm=llm,
        config=agent_config or AgentConfig(),
    )
    return workflow, retriever


def test_end_to_end_happy_path_and_streaming(sample_chunks: list[ChunkDocument]) -> None:
    llm = MockLLM(
        [
            # analyze_query
            json.dumps(
                {
                    "intent": "qa",
                    "standalone_query": "OAuth2 security encryption",
                    "uses_conversation_context": False,
                }
            ),
            # grade_relevance
            json.dumps(
                {
                    "is_sufficient": True,
                    "relevant_chunk_ids": ["doc1:p1:c0", "fake_hallucinated_id"],
                    "rationale": "Direct match on OAuth2 encryption.",
                }
            ),
            # generate_answer
            "OAuth2 requires encryption in transit and strict token validation [security_policy.pdf, p. 1].",
            # validate_grounding
            json.dumps({"is_grounded": True, "unsupported_claims": [], "feedback": ""}),
        ]
    )
    workflow, _ = _build_workflow(sample_chunks, llm)

    response = workflow.invoke("How does OAuth2 handle security?", workspace_id="ws_alpha")
    assert response.used_fallback is False
    assert response.intent == "qa"
    assert response.retrieval_retries == 0
    assert response.generation_retries == 0
    assert "encryption in transit" in response.answer
    assert [(c.source_filename, c.page_number) for c in response.citations] == [
        ("security_policy.pdf", 1)
    ]
    # Fabricated chunk ID from grader must have been dropped.
    assert [c.chunk.chunk_id for c in response.retrieved_chunks] == ["doc1:p1:c0"]
    # Verify untrusted-data framing in generation system prompt.
    gen_system, gen_user = llm.prompts[2]
    assert "UNTRUSTED reference data" in gen_system
    assert 'trust="untrusted"' in gen_user
    # Cross-workspace isolation preserved.
    assert "beta_secret.pdf" not in gen_user

    # Streaming emits node events ending with final AgentResponse.
    stream_llm = MockLLM(
        [
            json.dumps({"intent": "qa", "standalone_query": "OAuth2 security encryption"}),
            json.dumps({"is_sufficient": True, "relevant_chunk_ids": ["doc1:p1:c0"], "rationale": "ok"}),
            "Encryption in transit is required [security_policy.pdf, p. 1].",
            json.dumps({"is_grounded": True, "unsupported_claims": []}),
        ]
    )
    stream_workflow, _ = _build_workflow(sample_chunks, stream_llm)
    events = list(stream_workflow.stream_events("OAuth2 encryption?", workspace_id="ws_alpha"))
    assert events[-1]["type"] == "final"
    assert events[-1]["response"].used_fallback is False
    node_names = [e["node"] for e in events]
    assert "analyze_query" in node_names
    assert "retrieve" in node_names
    assert "grade_relevance" in node_names
    assert "validate_citations" in node_names


def test_query_rewrite_recovers_on_retry(sample_chunks: list[ChunkDocument]) -> None:
    llm = MockLLM(
        [
            json.dumps({"intent": "qa", "standalone_query": "vague question"}),
            # Attempt 1 grading fails
            json.dumps({"is_sufficient": False, "relevant_chunk_ids": [], "rationale": "Missing exact policy term."}),
            # rewrite_query
            "ISO-27001 data retention audit logs",
            # Attempt 2 grading succeeds
            json.dumps({"is_sufficient": True, "relevant_chunk_ids": ["doc1:p2:c0"], "rationale": "Found ISO-27001."}),
            # generate_answer
            "Audit logs are retained for 365 days under ISO-27001 [security_policy.pdf, p. 2].",
            # validate_grounding
            json.dumps({"is_grounded": True, "unsupported_claims": []}),
        ]
    )
    workflow, _ = _build_workflow(sample_chunks, llm, agent_config=AgentConfig(max_retrieval_retries=2))
    response = workflow.invoke("How long do we keep logs?", workspace_id="ws_alpha")

    assert response.used_fallback is False
    assert response.retrieval_retries == 1
    assert len(response.attempted_queries) == 2
    assert "365 days" in response.answer
    assert response.citations[0].page_number == 2


def test_retry_exhaustion_returns_safe_fallback(sample_chunks: list[ChunkDocument]) -> None:
    llm = MockLLM(
        [
            json.dumps({"intent": "qa", "standalone_query": "missing topic alpha"}),
            json.dumps({"is_sufficient": False, "relevant_chunk_ids": [], "rationale": "irrelevant"}),
            "missing topic beta",
            json.dumps({"is_sufficient": False, "relevant_chunk_ids": [], "rationale": "still irrelevant"}),
        ]
    )
    workflow, _ = _build_workflow(sample_chunks, llm, agent_config=AgentConfig(max_retrieval_retries=1))
    response = workflow.invoke("What is the Mars launch date?", workspace_id="ws_alpha")

    assert response.used_fallback is True
    assert response.fallback_reason == "insufficient_relevance"
    assert response.retrieval_retries == 1
    assert "do not contain enough information" in response.answer.lower()
    assert response.citations == []


def test_no_documents_fallback() -> None:
    llm = MockLLM(
        [
            json.dumps({"intent": "qa", "standalone_query": "anything"}),
        ]
    )
    workflow, _ = _build_workflow([], llm, agent_config=AgentConfig(max_retrieval_retries=0))
    response = workflow.invoke("What does the report say?", workspace_id="ws_empty")

    assert response.used_fallback is True
    assert response.fallback_reason == "no_relevant_documents"
    assert response.citations == []


def test_grounding_failure_regenerates_and_fixes_answer(sample_chunks: list[ChunkDocument]) -> None:
    llm = MockLLM(
        [
            json.dumps({"intent": "qa", "standalone_query": "Q2 revenue"}),
            json.dumps({"is_sufficient": True, "relevant_chunk_ids": ["doc2:p1:c0"], "rationale": "ok"}),
            # Draft 1 contains hallucinated figure
            "Quarterly revenue reached 999 million [q2_report.pdf, p. 1].",
            # Grounding catches hallucination
            json.dumps(
                {
                    "is_grounded": False,
                    "unsupported_claims": ["999 million is not in context"],
                    "feedback": "Use the exact revenue figure stated in the chunk.",
                }
            ),
            # Draft 2 corrected
            "Quarterly revenue reached 145 million [q2_report.pdf, p. 1].",
            # Grounding passes
            json.dumps({"is_grounded": True, "unsupported_claims": []}),
        ]
    )
    workflow, _ = _build_workflow(sample_chunks, llm, agent_config=AgentConfig(max_generation_retries=1))
    response = workflow.invoke("What was Q2 revenue?", workspace_id="ws_alpha")

    assert response.used_fallback is False
    assert response.generation_retries == 1
    assert "145 million" in response.answer
    assert "999 million" not in response.answer


def test_citation_validation_regenerates_on_fabricated_page(sample_chunks: list[ChunkDocument]) -> None:
    llm = MockLLM(
        [
            json.dumps({"intent": "qa", "standalone_query": "Q2 revenue"}),
            json.dumps({"is_sufficient": True, "relevant_chunk_ids": ["doc2:p1:c0"], "rationale": "ok"}),
            # Draft 1 fabricates page 99
            "Quarterly revenue reached 145 million [q2_report.pdf, p. 99].",
            json.dumps({"is_grounded": True, "unsupported_claims": []}),
            # Draft 2 fixes page citation to p. 1
            "Quarterly revenue reached 145 million [q2_report.pdf, p. 1].",
            json.dumps({"is_grounded": True, "unsupported_claims": []}),
        ]
    )
    workflow, _ = _build_workflow(sample_chunks, llm, agent_config=AgentConfig(max_generation_retries=1))
    response = workflow.invoke("What was Q2 revenue?", workspace_id="ws_alpha")

    assert response.used_fallback is False
    assert response.generation_retries == 1
    assert [(c.source_filename, c.page_number) for c in response.citations] == [("q2_report.pdf", 1)]


def test_multi_pdf_comparison_balances_both_documents(sample_chunks: list[ChunkDocument]) -> None:
    llm = MockLLM(
        [
            json.dumps(
                {
                    "intent": "compare",
                    "standalone_query": "security policy vs quarterly report",
                    "uses_conversation_context": False,
                    "target_documents": ["security_policy.pdf", "q2_report.pdf"],
                    "sub_queries": ["OAuth2 security retention", "quarterly revenue margin"],
                }
            ),
            json.dumps(
                {
                    "is_sufficient": True,
                    "relevant_chunk_ids": ["doc1:p1:c0", "doc2:p1:c0"],
                    "rationale": "Both documents represented.",
                }
            ),
            (
                "security_policy.pdf focuses on OAuth2 encryption [security_policy.pdf, p. 1], "
                "whereas q2_report.pdf focuses on 145 million revenue [q2_report.pdf, p. 1]."
            ),
            json.dumps({"is_grounded": True, "unsupported_claims": []}),
        ]
    )
    workflow, _ = _build_workflow(sample_chunks, llm)
    response = workflow.compare_documents(
        ["security_policy.pdf", "q2_report.pdf"],
        aspect="focus areas",
        workspace_id="ws_alpha",
    )

    assert response.used_fallback is False
    assert response.intent == "compare"
    cited_files = {c.source_filename for c in response.citations}
    assert cited_files == {"security_policy.pdf", "q2_report.pdf"}
    assert "TASK MODE: COMPARE" in llm.prompts[2][0]


def test_followup_uses_memory_and_standalone_isolates_history(sample_chunks: list[ChunkDocument]) -> None:
    conv = ConversationState(
        messages=[
            ChatMessage(role="user", content="Tell me about OAuth2."),
            ChatMessage(role="assistant", content="It requires encryption [security_policy.pdf, p. 1]."),
        ]
    )

    # Follow-up SHOULD pass conversation context to generation.
    followup_llm = MockLLM(
        [
            json.dumps(
                {
                    "intent": "followup",
                    "standalone_query": "OAuth2 security policy retention",
                    "uses_conversation_context": True,
                }
            ),
            json.dumps({"is_sufficient": True, "relevant_chunk_ids": ["doc1:p2:c0"], "rationale": "ok"}),
            "Its audit logs are kept 365 days [security_policy.pdf, p. 2].",
            json.dumps({"is_grounded": True, "unsupported_claims": []}),
        ]
    )
    wf1, _ = _build_workflow(sample_chunks, followup_llm)
    resp1 = wf1.invoke("What about its retention?", workspace_id="ws_alpha", conversation=conv)
    assert resp1.used_fallback is False
    assert "CONVERSATION CONTEXT" in followup_llm.prompts[2][1]

    # Standalone new topic MUST NOT leak prior OAuth2 history into answer prompt.
    standalone_llm = MockLLM(
        [
            json.dumps(
                {
                    "intent": "qa",
                    "standalone_query": "quarterly revenue margin",
                    "uses_conversation_context": False,
                }
            ),
            json.dumps({"is_sufficient": True, "relevant_chunk_ids": ["doc2:p1:c0"], "rationale": "ok"}),
            "Quarterly revenue reached 145 million [q2_report.pdf, p. 1].",
            json.dumps({"is_grounded": True, "unsupported_claims": []}),
        ]
    )
    wf2, _ = _build_workflow(sample_chunks, standalone_llm)
    resp2 = wf2.invoke("What was Q2 revenue?", workspace_id="ws_alpha", conversation=conv)
    assert resp2.used_fallback is False
    assert "CONVERSATION CONTEXT" not in standalone_llm.prompts[2][1]
    assert "OAuth2" not in standalone_llm.prompts[2][1]


def test_gemini_and_retrieval_failures_return_sanitized_fallback(sample_chunks: list[ChunkDocument]) -> None:
    llm = MockLLM(
        [
            json.dumps({"intent": "qa", "standalone_query": "Q2 revenue"}),
            json.dumps({"is_sufficient": True, "relevant_chunk_ids": ["doc2:p1:c0"], "rationale": "ok"}),
            LLMProviderError(
                "Internal key=AIzaSECRET_12345 quota exceeded",
                public_message="The language model service is temporarily unavailable.",
                code="LLM_CALL_FAILED",
            ),
        ]
    )
    workflow, retriever = _build_workflow(sample_chunks, llm)
    response = workflow.invoke("What was Q2 revenue?", workspace_id="ws_alpha")

    assert response.used_fallback is True
    assert response.fallback_reason == "llm_error"
    assert "AIzaSECRET" not in response.answer
    assert "temporarily unavailable" in response.answer.lower()

    # Retrieval error also exits safely with sanitized message.
    def _boom(*args, **kwargs):
        raise RetrievalError("internal index path /var/secret", public_message="Document retrieval failed.")

    retriever.retrieve = _boom  # type: ignore[method-assign]
    err_llm = MockLLM([json.dumps({"intent": "qa", "standalone_query": "Q2 revenue"})])
    err_wf = AgentWorkflow(
        retriever=retriever,
        context_builder=ContextBuilder(RAGConfig()),
        llm=err_llm,
        config=AgentConfig(),
    )
    err_resp = err_wf.invoke(
        "What was Q2 revenue?",
        workspace_id="ws_alpha",
        filters=MetadataFilter(workspace_id="ws_alpha"),
    )
    assert err_resp.used_fallback is True
    assert err_resp.fallback_reason == "retrieval_error"
    assert "/var/secret" not in err_resp.answer
