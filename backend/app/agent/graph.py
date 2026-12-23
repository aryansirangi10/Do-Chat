"""Compiled LangGraph Agentic RAG workflow with streaming, comparison, and summarization."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from langgraph.graph import END, START, StateGraph

from backend.app.agent.llm import GeminiLLMProvider, LLMProvider
from backend.app.agent.memory import ConversationMemory
from backend.app.agent.models import AgentResponse, ConversationState
from backend.app.agent.nodes import AgentNodes
from backend.app.agent.routing import (
    route_after_analysis,
    route_after_citations,
    route_after_generation,
    route_after_grading,
    route_after_grounding,
    route_after_retrieval,
)
from backend.app.agent.state import AgentState, create_initial_state
from backend.app.core.config import AgentConfig, RAGConfig, get_agent_config, get_rag_config
from backend.app.core.logging import get_logger
from backend.app.rag.bm25 import BM25Retriever
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.embeddings import HuggingFaceEmbeddingsProvider
from backend.app.rag.hybrid import HybridRetriever
from backend.app.rag.models import MetadataFilter
from backend.app.rag.reranker import CrossEncoderReranker
from backend.app.rag.vector_store import FAISSVectorStore

logger = get_logger(__name__)


def build_agent_graph(nodes: AgentNodes, config: AgentConfig) -> Any:
    """Construct and compile the typed 9-node conditional LangGraph workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("analyze_query", nodes.analyze_query)
    graph.add_node("retrieve", nodes.retrieve)
    graph.add_node("grade_relevance", nodes.grade_relevance)
    graph.add_node("rewrite_query", nodes.rewrite_query)
    graph.add_node("build_context", nodes.build_context)
    graph.add_node("generate_answer", nodes.generate_answer)
    graph.add_node("validate_grounding", nodes.validate_grounding)
    graph.add_node("validate_citations", nodes.validate_citations)
    graph.add_node("final_response", nodes.final_response)

    graph.add_edge(START, "analyze_query")
    graph.add_conditional_edges(
        "analyze_query",
        route_after_analysis,
        {"retrieve": "retrieve", "final_response": "final_response"},
    )
    def _grade_router(state: AgentState) -> str:
        return route_after_grading(state, config)

    def _grounding_router(state: AgentState) -> str:
        return route_after_grounding(state, config)

    def _citation_router(state: AgentState) -> str:
        return route_after_citations(state, config)

    graph.add_conditional_edges(
        "retrieve",
        route_after_retrieval,
        {"grade_relevance": "grade_relevance", "final_response": "final_response"},
    )
    graph.add_conditional_edges(
        "grade_relevance",
        _grade_router,
        {
            "build_context": "build_context",
            "rewrite_query": "rewrite_query",
            "final_response": "final_response",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("build_context", "generate_answer")
    graph.add_conditional_edges(
        "generate_answer",
        route_after_generation,
        {"validate_grounding": "validate_grounding", "final_response": "final_response"},
    )
    graph.add_conditional_edges(
        "validate_grounding",
        _grounding_router,
        {
            "validate_citations": "validate_citations",
            "generate_answer": "generate_answer",
            "final_response": "final_response",
        },
    )
    graph.add_conditional_edges(
        "validate_citations",
        _citation_router,
        {
            "final_response": "final_response",
            "generate_answer": "generate_answer",
        },
    )
    graph.add_edge("final_response", END)

    return graph.compile()


class AgentWorkflow:
    """High-level facade for executing and streaming the Agentic RAG LangGraph."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        context_builder: ContextBuilder,
        llm: LLMProvider,
        config: AgentConfig | None = None,
        memory: ConversationMemory | None = None,
    ) -> None:
        self._config = config or get_agent_config()
        self._memory = memory or ConversationMemory(self._config, llm=llm)
        self._nodes = AgentNodes(
            retriever=retriever,
            context_builder=context_builder,
            llm=llm,
            memory=self._memory,
            config=self._config,
        )
        self._graph = build_agent_graph(self._nodes, self._config)
        # Hard LangGraph engine safeguard against accidental cyclic execution.
        self._recursion_limit = (
            (self._config.max_retrieval_retries + self._config.max_generation_retries) * 6 + 15
        )

    def _validate_question(self, question: str) -> str:
        trimmed = (question or "").strip()
        if len(trimmed) > self._config.max_question_chars:
            trimmed = trimmed[: self._config.max_question_chars]
        return trimmed

    def invoke(
        self,
        question: str,
        *,
        workspace_id: str = "default",
        filters: MetadataFilter | None = None,
        conversation: ConversationState | None = None,
    ) -> AgentResponse:
        """Run the full conditional workflow and return a validated AgentResponse."""
        clean_question = self._validate_question(question)
        initial_state = create_initial_state(
            clean_question,
            workspace_id=workspace_id,
            filters=filters,
            conversation=conversation,
        )
        try:
            final_state = self._graph.invoke(
                initial_state,
                config={"recursion_limit": self._recursion_limit},
            )
            response = final_state.get("response")
            if isinstance(response, AgentResponse):
                return response
        except Exception as exc:
            logger.error("Agent workflow execution failed", extra={"error_type": type(exc).__name__})
        return AgentResponse(
            question=clean_question,
            answer="I encountered a temporary issue while processing your request. Please try again.",
            used_fallback=True,
            fallback_reason="graph_execution_error",
            conversation=conversation or ConversationState(),
        )

    def stream_events(
        self,
        question: str,
        *,
        workspace_id: str = "default",
        filters: MetadataFilter | None = None,
        conversation: ConversationState | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield incremental node status updates followed by the final AgentResponse."""
        clean_question = self._validate_question(question)
        initial_state = create_initial_state(
            clean_question,
            workspace_id=workspace_id,
            filters=filters,
            conversation=conversation,
        )
        try:
            for update in self._graph.stream(
                initial_state,
                config={"recursion_limit": self._recursion_limit},
                stream_mode="updates",
            ):
                for node_name, node_output in update.items():
                    event: dict[str, Any] = {"type": "node", "node": node_name}
                    if node_name == "final_response" and isinstance(node_output, dict):
                        resp = node_output.get("response")
                        if isinstance(resp, AgentResponse):
                            event["type"] = "final"
                            event["response"] = resp
                    yield event
        except Exception as exc:
            logger.error("Agent workflow stream failed", extra={"error_type": type(exc).__name__})
            yield {
                "type": "final",
                "response": AgentResponse(
                    question=clean_question,
                    answer="I encountered a temporary issue while processing your request. Please try again.",
                    used_fallback=True,
                    fallback_reason="graph_stream_error",
                    conversation=conversation or ConversationState(),
                ),
            }

    def compare_documents(
        self,
        doc_ids_or_filenames: list[str],
        *,
        aspect: str = "key findings, metrics, and differences",
        workspace_id: str = "default",
        by_doc_id: bool = False,
        conversation: ConversationState | None = None,
    ) -> AgentResponse:
        """Compare two or more documents within *workspace_id*."""
        targets = [item.strip() for item in doc_ids_or_filenames if item.strip()]
        if len(targets) < 2:
            return AgentResponse(
                question=f"Compare documents: {aspect}",
                answer="Please select at least two documents to compare.",
                intent="compare",
                used_fallback=True,
                fallback_reason="insufficient_comparison_targets",
                conversation=conversation or ConversationState(),
            )
        scoped_filter = (
            MetadataFilter(workspace_id=workspace_id, doc_ids=frozenset(targets))
            if by_doc_id
            else MetadataFilter(workspace_id=workspace_id, source_filenames=frozenset(targets))
        )
        question = f"Compare the following documents regarding {aspect}: {', '.join(targets)}."
        return self.invoke(
            question,
            workspace_id=workspace_id,
            filters=scoped_filter,
            conversation=conversation,
        )

    def summarize_documents(
        self,
        doc_ids_or_filenames: list[str] | None = None,
        *,
        focus: str = "key findings, figures, and conclusions",
        workspace_id: str = "default",
        by_doc_id: bool = False,
        conversation: ConversationState | None = None,
    ) -> AgentResponse:
        """Summarize one or more documents within *workspace_id*."""
        scoped_filter: MetadataFilter | None
        if doc_ids_or_filenames:
            targets = [item.strip() for item in doc_ids_or_filenames if item.strip()]
            scoped_filter = (
                MetadataFilter(workspace_id=workspace_id, doc_ids=frozenset(targets))
                if by_doc_id
                else MetadataFilter(workspace_id=workspace_id, source_filenames=frozenset(targets))
            )
            label = ", ".join(targets)
        else:
            scoped_filter = MetadataFilter(workspace_id=workspace_id)
            label = "the indexed documents"
        question = f"Summarize {focus} across {label}."
        return self.invoke(
            question,
            workspace_id=workspace_id,
            filters=scoped_filter,
            conversation=conversation,
        )


def create_default_workflow(
    *,
    rag_config: RAGConfig | None = None,
    agent_config: AgentConfig | None = None,
) -> tuple[AgentWorkflow, HybridRetriever]:
    """Assemble a lazy-initialized AgentWorkflow wired directly to Stage 2 components."""
    r_cfg = rag_config or get_rag_config()
    a_cfg = agent_config or get_agent_config()

    embedder = HuggingFaceEmbeddingsProvider(
        model_name=r_cfg.embedding_model_name,
        device=r_cfg.embedding_device,
        batch_size=r_cfg.embedding_batch_size,
        normalize_embeddings=r_cfg.normalize_embeddings,
    )
    vector_store = FAISSVectorStore(embedder)
    bm25 = BM25Retriever()
    reranker = (
        CrossEncoderReranker(
            model_name=r_cfg.reranker_model_name,
            device=r_cfg.reranker_device,
            batch_size=r_cfg.reranker_batch_size,
        )
        if r_cfg.enable_reranking
        else None
    )
    retriever = HybridRetriever(
        vector_store,
        bm25,
        reranker=reranker,
        config=r_cfg,
    )
    context_builder = ContextBuilder(r_cfg)
    llm = GeminiLLMProvider(a_cfg)
    workflow = AgentWorkflow(
        retriever=retriever,
        context_builder=context_builder,
        llm=llm,
        config=a_cfg,
    )
    return workflow, retriever
