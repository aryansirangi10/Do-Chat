"""Modular LangGraph node implementations integrating Stage 2 retrieval components."""

from __future__ import annotations

import time
from typing import Any

from backend.app.agent.citations import (
    is_refusal_answer,
    strip_invalid_citations,
    validate_answer_citations,
)
from backend.app.agent.llm import LLMProvider, extract_json_object
from backend.app.agent.memory import ConversationMemory
from backend.app.agent.models import (
    AgentResponse,
    AgentTraceEvent,
    Citation,
    GroundingResult,
    QueryAnalysis,
    RelevanceGrade,
)
from backend.app.agent.prompts import (
    ANALYZE_QUERY_SYSTEM,
    GRADE_RELEVANCE_SYSTEM,
    GROUNDING_SYSTEM,
    REWRITE_QUERY_SYSTEM,
    build_answer_system_prompt,
    build_answer_user_prompt,
)
from backend.app.agent.state import AgentState
from backend.app.core.config import AgentConfig
from backend.app.core.exceptions import DoChatError, LLMProviderError
from backend.app.core.logging import get_logger
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.hybrid import HybridRetriever, deduplicate_chunks
from backend.app.rag.models import MetadataFilter, RetrievedChunk

logger = get_logger(__name__)

_COMPARE_KEYWORDS = ("compare", "comparison", "versus", "vs.", " vs ", "difference between", "differ")
_SUMMARIZE_KEYWORDS = ("summarize", "summary", "overview", "key takeaways", "tldr", "tl;dr")
_SAFE_NO_EVIDENCE_ANSWER = (
    "The uploaded documents do not contain enough information to answer this question."
)
_SAFE_ERROR_ANSWER = (
    "I encountered a temporary issue while processing your request. Please try again."
)


def _elapsed_ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000.0, 2)


def _append_trace(
    state: AgentState,
    *,
    node: str,
    status: str,
    start: float,
    details: dict[str, Any] | None = None,
) -> list[AgentTraceEvent]:
    event = AgentTraceEvent(
        node=node,
        status=status,  # type: ignore[arg-type]
        latency_ms=_elapsed_ms(start),
        details=details or {},
    )
    return [*state["trace"], event]


def _heuristic_analysis(question: str, has_history: bool) -> QueryAnalysis:
    """Lightweight deterministic fallback if structured query-analysis parsing fails."""
    lowered = question.lower()
    if any(kw in lowered for kw in _COMPARE_KEYWORDS):
        return QueryAnalysis(
            intent="compare",
            standalone_query=question,
            uses_conversation_context=False,
            rationale="heuristic_compare_keyword",
        )
    if any(kw in lowered for kw in _SUMMARIZE_KEYWORDS):
        return QueryAnalysis(
            intent="summarize",
            standalone_query=question,
            uses_conversation_context=False,
            rationale="heuristic_summarize_keyword",
        )
    followup_tokens = ("it", "its", "they", "them", "that", "those", "this section", "previous")
    is_followup = has_history and any(
        f" {tok} " in f" {lowered} " or lowered.startswith(f"{tok} ") for tok in followup_tokens
    )
    return QueryAnalysis(
        intent="followup" if is_followup else "qa",
        standalone_query=question,
        uses_conversation_context=is_followup,
        rationale="heuristic_fallback",
    )


class AgentNodes:
    """Encapsulates all 9 typed LangGraph nodes with clean dependency injection."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        context_builder: ContextBuilder,
        llm: LLMProvider,
        memory: ConversationMemory | None = None,
        config: AgentConfig | None = None,
    ) -> None:
        self._retriever = retriever
        self._context_builder = context_builder
        self._llm = llm
        self._config = config or AgentConfig()
        self._memory = memory or ConversationMemory(self._config, llm=llm)

    # ── 1. analyze_query ──────────────────────────────────────────────────────
    def analyze_query(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        question = state["question"]

        if not question:
            return {
                "analysis": QueryAnalysis(intent="out_of_scope", standalone_query=""),
                "used_fallback": True,
                "fallback_reason": "empty_question",
                "final_answer": "Please enter a question about your uploaded documents.",
                "trace": _append_trace(state, node="analyze_query", status="fallback", start=start),
            }

        history = state["conversation"]
        has_history = bool(history.messages or history.summary.strip())
        history_text = self._memory.format_for_analysis(history) if has_history else ""

        user_prompt_parts = [f"USER QUESTION:\n{question}"]
        if history_text:
            user_prompt_parts.append(f"CONVERSATION HISTORY:\n{history_text}")
        if state["filters"] and state["filters"].source_filenames:
            docs = ", ".join(sorted(state["filters"].source_filenames))
            user_prompt_parts.append(f"FILTERED DOCUMENTS:\n{docs}")

        status = "ok"
        try:
            raw = self._llm.generate(
                system_prompt=ANALYZE_QUERY_SYSTEM,
                user_prompt="\n\n".join(user_prompt_parts),
            )
            payload = extract_json_object(raw)
            analysis = QueryAnalysis.model_validate(payload)
            if not analysis.standalone_query.strip():
                analysis.standalone_query = question
        except Exception as exc:
            logger.warning(
                "Query analysis fell back to heuristic",
                extra={"error_type": type(exc).__name__},
            )
            analysis = _heuristic_analysis(question, has_history=has_history)
            status = "fallback"

        active_query = analysis.standalone_query.strip() or question
        if analysis.intent == "out_of_scope":
            return {
                "analysis": analysis,
                "active_query": active_query,
                "used_fallback": True,
                "fallback_reason": "out_of_scope",
                "final_answer": (
                    "I am designed to answer questions strictly about your uploaded PDF documents. "
                    "Please ask a question related to your indexed files."
                ),
                "trace": _append_trace(
                    state,
                    node="analyze_query",
                    status="fallback",
                    start=start,
                    details={"intent": analysis.intent},
                ),
            }

        logger.info(
            "Query analyzed",
            extra={
                "intent": analysis.intent,
                "uses_history": analysis.uses_conversation_context,
                "target_docs_count": len(analysis.target_documents),
            },
        )
        return {
            "analysis": analysis,
            "active_query": active_query,
            "trace": _append_trace(
                state,
                node="analyze_query",
                status=status,
                start=start,
                details={
                    "intent": analysis.intent,
                    "uses_conversation_context": analysis.uses_conversation_context,
                },
            ),
        }

    # ── 2. retrieve ───────────────────────────────────────────────────────────
    def retrieve(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        query = state["active_query"] or state["question"]
        attempted = [*state["attempted_queries"], query]
        base_filter = state["filters"] or MetadataFilter(workspace_id=state["workspace_id"])
        analysis = state.get("analysis")

        try:
            hits = self._run_retrieval(query=query, base_filter=base_filter, analysis=analysis)
        except DoChatError as exc:
            logger.error("Retrieval failed", extra={"error_code": exc.code})
            return {
                "retrieved_chunks": [],
                "relevant_chunks": [],
                "attempted_queries": attempted,
                "retrieval_error": exc.code,
                "used_fallback": True,
                "fallback_reason": "retrieval_error",
                "final_answer": exc.public_message,
                "trace": _append_trace(
                    state,
                    node="retrieve",
                    status="error",
                    start=start,
                    details={"error_code": exc.code},
                ),
            }
        except Exception as exc:
            logger.error("Unexpected retrieval failure", extra={"error_type": type(exc).__name__})
            return {
                "retrieved_chunks": [],
                "relevant_chunks": [],
                "attempted_queries": attempted,
                "retrieval_error": "RETRIEVAL_ERROR",
                "used_fallback": True,
                "fallback_reason": "retrieval_error",
                "final_answer": _SAFE_ERROR_ANSWER,
                "trace": _append_trace(
                    state,
                    node="retrieve",
                    status="error",
                    start=start,
                    details={"error_type": type(exc).__name__},
                ),
            }

        logger.info(
            "Retrieval completed",
            extra={
                "hits": len(hits),
                "retry": state["retrieval_retries"],
                "intent": analysis.intent if analysis else "qa",
            },
        )
        return {
            "retrieved_chunks": hits,
            "attempted_queries": attempted,
            "retrieval_error": None,
            "trace": _append_trace(
                state,
                node="retrieve",
                status="ok",
                start=start,
                details={"hit_count": len(hits), "retry": state["retrieval_retries"]},
            ),
        }

    def _run_retrieval(
        self,
        *,
        query: str,
        base_filter: MetadataFilter,
        analysis: QueryAnalysis | None,
    ) -> list[RetrievedChunk]:
        """Execute single-query or balanced per-document comparison retrieval."""
        if analysis is not None and analysis.intent == "compare":
            per_doc_hits: list[RetrievedChunk] = []
            # Prefer explicit filter doc_ids / filenames; otherwise use analyzer targets.
            if base_filter.doc_ids and len(base_filter.doc_ids) >= 2:
                for idx, doc_id in enumerate(sorted(base_filter.doc_ids)):
                    sub_query = (
                        analysis.sub_queries[idx]
                        if idx < len(analysis.sub_queries)
                        else query
                    )
                    scoped = MetadataFilter(
                        workspace_id=base_filter.workspace_id,
                        doc_ids=frozenset({doc_id}),
                        content_types=base_filter.content_types,
                        custom=dict(base_filter.custom),
                    )
                    per_doc_hits.extend(
                        self._retriever.retrieve(
                            sub_query,
                            filters=scoped,
                            top_k=self._config.compare_per_doc_top_k,
                        )
                    )
            elif base_filter.source_filenames and len(base_filter.source_filenames) >= 2:
                for idx, fname in enumerate(sorted(base_filter.source_filenames)):
                    sub_query = (
                        analysis.sub_queries[idx]
                        if idx < len(analysis.sub_queries)
                        else query
                    )
                    scoped = MetadataFilter(
                        workspace_id=base_filter.workspace_id,
                        source_filenames=frozenset({fname}),
                        content_types=base_filter.content_types,
                        custom=dict(base_filter.custom),
                    )
                    per_doc_hits.extend(
                        self._retriever.retrieve(
                            sub_query,
                            filters=scoped,
                            top_k=self._config.compare_per_doc_top_k,
                        )
                    )
            elif len(analysis.target_documents) >= 2:
                for idx, fname in enumerate(analysis.target_documents):
                    sub_query = (
                        analysis.sub_queries[idx]
                        if idx < len(analysis.sub_queries)
                        else query
                    )
                    scoped = MetadataFilter(
                        workspace_id=base_filter.workspace_id,
                        doc_ids=base_filter.doc_ids,
                        source_filenames=frozenset({fname}),
                        content_types=base_filter.content_types,
                        custom=dict(base_filter.custom),
                    )
                    per_doc_hits.extend(
                        self._retriever.retrieve(
                            sub_query,
                            filters=scoped,
                            top_k=self._config.compare_per_doc_top_k,
                        )
                    )

            if per_doc_hits:
                return deduplicate_chunks(per_doc_hits)

        return self._retriever.retrieve(query, filters=base_filter)

    # ── 3. grade_relevance ────────────────────────────────────────────────────
    def grade_relevance(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        chunks = state["retrieved_chunks"]

        # Optional caller-calibrated score filter (defaults to None — never hardcoded).
        if self._config.min_relevance_score is not None:
            chunks = [c for c in chunks if c.score >= self._config.min_relevance_score]

        if not chunks:
            grade = RelevanceGrade(
                is_sufficient=False,
                relevant_chunk_ids=[],
                rationale="No candidate chunks were retrieved.",
            )
            return {
                "relevant_chunks": [],
                "relevance_grade": grade,
                "used_fallback": state["retrieval_retries"] >= self._config.max_retrieval_retries,
                "fallback_reason": "no_relevant_documents",
                "final_answer": _SAFE_NO_EVIDENCE_ANSWER,
                "trace": _append_trace(
                    state,
                    node="grade_relevance",
                    status="fallback",
                    start=start,
                    details={"relevant_count": 0},
                ),
            }

        chunk_map = {hit.chunk.chunk_id: hit for hit in chunks}
        preview_context = self._context_builder.build(chunks).formatted_context
        user_prompt = f"USER QUESTION:\n{state['question']}\n\nRETRIEVED CHUNKS:\n{preview_context}"

        try:
            raw = self._llm.generate(
                system_prompt=GRADE_RELEVANCE_SYSTEM,
                user_prompt=user_prompt,
            )
            payload = extract_json_object(raw)
            parsed = RelevanceGrade.model_validate(payload)
            # Filter strictly against actual retrieved chunk IDs to block fabricated IDs.
            valid_ids = [cid for cid in parsed.relevant_chunk_ids if cid in chunk_map]
            relevant = [chunk_map[cid] for cid in valid_ids]
            is_sufficient = parsed.is_sufficient and len(relevant) >= self._config.min_relevant_chunks
            grade = RelevanceGrade(
                is_sufficient=is_sufficient,
                relevant_chunk_ids=valid_ids,
                rationale=parsed.rationale,
            )
            status = "ok" if is_sufficient else "retry"
        except Exception as exc:
            logger.warning(
                "Relevance grading failed; refusing to invent confidence",
                extra={"error_type": type(exc).__name__},
            )
            grade = RelevanceGrade(
                is_sufficient=False,
                relevant_chunk_ids=[],
                rationale="Relevance grading unavailable.",
                grading_failed=True,
            )
            relevant = []
            status = "error"

        updates: dict[str, Any] = {
            "relevant_chunks": relevant,
            "relevance_grade": grade,
            "trace": _append_trace(
                state,
                node="grade_relevance",
                status=status,
                start=start,
                details={
                    "candidate_count": len(chunks),
                    "relevant_count": len(relevant),
                    "is_sufficient": grade.is_sufficient,
                },
            ),
        }
        if not grade.is_sufficient and state["retrieval_retries"] >= self._config.max_retrieval_retries:
            updates["used_fallback"] = True
            updates["fallback_reason"] = (
                "grading_error" if grade.grading_failed else "insufficient_relevance"
            )
            updates["final_answer"] = _SAFE_NO_EVIDENCE_ANSWER
        return updates

    # ── 4. rewrite_query ──────────────────────────────────────────────────────
    def rewrite_query(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        next_retry = state["retrieval_retries"] + 1
        attempted = state["attempted_queries"]
        rationale = state["relevance_grade"].rationale if state["relevance_grade"] else ""

        user_prompt = (
            f"ORIGINAL QUESTION:\n{state['question']}\n\n"
            f"PREVIOUS ATTEMPTED QUERIES:\n" + "\n".join(f"- {q}" for q in attempted) + "\n\n"
            f"WHY RETRIEVAL FELL SHORT:\n{rationale or 'Insufficient relevant evidence found.'}"
        )

        rewritten = ""
        try:
            candidate = self._llm.generate(
                system_prompt=REWRITE_QUERY_SYSTEM,
                user_prompt=user_prompt,
            ).strip()
            if candidate and candidate.lower() not in {q.lower() for q in attempted}:
                rewritten = candidate
        except Exception as exc:
            logger.warning("Query rewrite failed", extra={"error_type": type(exc).__name__})

        if not rewritten:
            rewritten = f"{state['question']} key details summary"
            if rewritten.lower() in {q.lower() for q in attempted}:
                rewritten = f"{state['question']} evidence metrics"

        logger.info("Query rewritten for retry", extra={"retry_attempt": next_retry})
        return {
            "active_query": rewritten,
            "retrieval_retries": next_retry,
            "trace": _append_trace(
                state,
                node="rewrite_query",
                status="retry",
                start=start,
                details={"retry_attempt": next_retry},
            ),
        }

    # ── 5. build_context ──────────────────────────────────────────────────────
    def build_context(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        target_chunks = state["relevant_chunks"]
        built = self._context_builder.build(target_chunks)
        return {
            "built_context": built,
            "trace": _append_trace(
                state,
                node="build_context",
                status="ok",
                start=start,
                details={
                    "included_chunks": len(built.included_chunks),
                    "dropped_chunks": len(built.dropped_chunks),
                    "total_tokens": built.total_tokens,
                    "truncated": built.truncated,
                },
            ),
        }

    # ── 6. generate_answer ────────────────────────────────────────────────────
    def generate_answer(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        built = state["built_context"]
        if built is None or not built.formatted_context.strip():
            return {
                "draft_answer": _SAFE_NO_EVIDENCE_ANSWER,
                "generation_error": None,
                "used_fallback": True,
                "fallback_reason": "empty_context",
                "final_answer": _SAFE_NO_EVIDENCE_ANSWER,
                "trace": _append_trace(state, node="generate_answer", status="fallback", start=start),
            }

        is_regeneration = bool(state["regeneration_feedback"])
        next_gen_retries = state["generation_retries"] + (1 if is_regeneration else 0)
        analysis = state.get("analysis")
        intent = analysis.intent if analysis else "qa"
        history_snippet = self._memory.format_for_answer(
            state["conversation"],
            uses_conversation_context=bool(analysis and analysis.uses_conversation_context),
        )

        system_prompt = build_answer_system_prompt(intent)
        user_prompt = build_answer_user_prompt(
            question=state["question"],
            context=built.formatted_context,
            history_snippet=history_snippet,
            feedback=state["regeneration_feedback"],
        )

        try:
            draft = self._llm.generate(system_prompt=system_prompt, user_prompt=user_prompt).strip()
            if not draft:
                draft = _SAFE_NO_EVIDENCE_ANSWER
            return {
                "draft_answer": draft,
                "generation_retries": next_gen_retries,
                "generation_error": None,
                "regeneration_feedback": "",
                "trace": _append_trace(
                    state,
                    node="generate_answer",
                    status="retry" if is_regeneration else "ok",
                    start=start,
                    details={"intent": intent, "generation_retries": next_gen_retries},
                ),
            }
        except LLMProviderError as exc:
            logger.error("LLM generation error", extra={"error_code": exc.code})
            return {
                "draft_answer": "",
                "generation_retries": next_gen_retries,
                "generation_error": exc.code,
                "used_fallback": True,
                "fallback_reason": "llm_error",
                "final_answer": exc.public_message,
                "trace": _append_trace(
                    state,
                    node="generate_answer",
                    status="error",
                    start=start,
                    details={"error_code": exc.code},
                ),
            }
        except Exception as exc:
            logger.error("Unexpected LLM failure", extra={"error_type": type(exc).__name__})
            return {
                "draft_answer": "",
                "generation_retries": next_gen_retries,
                "generation_error": "LLM_CALL_FAILED",
                "used_fallback": True,
                "fallback_reason": "llm_error",
                "final_answer": _SAFE_ERROR_ANSWER,
                "trace": _append_trace(
                    state,
                    node="generate_answer",
                    status="error",
                    start=start,
                    details={"error_type": type(exc).__name__},
                ),
            }

    # ── 7. validate_grounding ─────────────────────────────────────────────────
    def validate_grounding(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        draft = state["draft_answer"]
        built = state["built_context"]

        if not self._config.enable_grounding_validation or is_refusal_answer(draft):
            return {
                "grounding": GroundingResult(is_grounded=True, feedback=""),
                "trace": _append_trace(state, node="validate_grounding", status="skipped", start=start),
            }

        context_text = built.formatted_context if built else ""
        user_prompt = (
            f"UNTRUSTED REFERENCE CONTEXT:\n{context_text}\n\n"
            f"DRAFT ANSWER:\n{draft}"
        )

        try:
            raw = self._llm.generate(
                system_prompt=GROUNDING_SYSTEM,
                user_prompt=user_prompt,
            )
            payload = extract_json_object(raw)
            result = GroundingResult.model_validate(payload)
        except Exception as exc:
            logger.warning(
                "Grounding verification failed",
                extra={"error_type": type(exc).__name__},
            )
            result = GroundingResult(
                is_grounded=False,
                unsupported_claims=["Automated grounding verification could not complete."],
                feedback="Rewrite concisely using only facts directly stated in the provided chunks.",
                validation_failed=True,
            )

        updates: dict[str, Any] = {
            "grounding": result,
            "trace": _append_trace(
                state,
                node="validate_grounding",
                status="ok" if result.is_grounded else "retry",
                start=start,
                details={
                    "is_grounded": result.is_grounded,
                    "unsupported_count": len(result.unsupported_claims),
                },
            ),
        }
        if not result.is_grounded:
            if state["generation_retries"] < self._config.max_generation_retries:
                claims_str = "; ".join(result.unsupported_claims)
                updates["regeneration_feedback"] = (
                    f"{result.feedback} Unsupported claims to remove or correct: {claims_str}".strip()
                )
            else:
                updates["used_fallback"] = True
                updates["fallback_reason"] = "grounding_validation_failed"
                updates["final_answer"] = _SAFE_NO_EVIDENCE_ANSWER
        return updates

    # ── 8. validate_citations ─────────────────────────────────────────────────
    def validate_citations(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        draft = state["draft_answer"]
        built = state["built_context"]
        included = built.included_chunks if built else []

        if not self._config.enable_citation_validation:
            default_citations = [
                Citation(
                    source_filename=hit.chunk.source_filename,
                    page_number=hit.chunk.page_number,
                    chunk_id=hit.chunk.chunk_id,
                    content_type=hit.chunk.content_type,
                )
                for hit in included
            ]
            return {
                "citation_validation": None,
                "verified_citations": default_citations,
                "final_answer": draft,
                "trace": _append_trace(state, node="validate_citations", status="skipped", start=start),
            }

        result = validate_answer_citations(
            draft,
            included,
            require_citations=self._config.require_citations_for_answers,
        )
        updates: dict[str, Any] = {
            "citation_validation": result,
            "verified_citations": result.cited_sources,
            "trace": _append_trace(
                state,
                node="validate_citations",
                status="ok" if result.is_valid else "retry",
                start=start,
                details={
                    "is_valid": result.is_valid,
                    "verified_count": len(result.cited_sources),
                    "invalid_count": len(result.invalid_citations),
                    "missing": result.missing_citations,
                },
            ),
        }

        if result.is_valid:
            updates["final_answer"] = draft
        elif state["generation_retries"] < self._config.max_generation_retries:
            updates["regeneration_feedback"] = result.feedback
        else:
            # Retries exhausted: strip fabricated citations or fall back cleanly.
            sanitized = strip_invalid_citations(draft, result.invalid_citations)
            updates["used_fallback"] = True
            updates["fallback_reason"] = "citation_validation_failed"
            if result.invalid_citations and not result.cited_sources or result.missing_citations:
                updates["final_answer"] = _SAFE_NO_EVIDENCE_ANSWER
            else:
                updates["final_answer"] = sanitized or _SAFE_NO_EVIDENCE_ANSWER
        return updates

    # ── 9. final_response ─────────────────────────────────────────────────────
    def final_response(self, state: AgentState) -> dict[str, Any]:
        start = time.perf_counter()
        answer = state["final_answer"].strip() or state["draft_answer"].strip() or _SAFE_NO_EVIDENCE_ANSWER
        used_fallback = bool(state["used_fallback"])
        citations = [] if used_fallback and not state["verified_citations"] else list(state["verified_citations"])

        updated_conversation = self._memory.append_turn(
            state["conversation"],
            user_question=state["question"],
            assistant_answer=answer,
        )
        trace = _append_trace(
            state,
            node="final_response",
            status="fallback" if used_fallback else "ok",
            start=start,
            details={
                "used_fallback": used_fallback,
                "fallback_reason": state["fallback_reason"],
                "citation_count": len(citations),
            },
        )
        response = AgentResponse(
            question=state["question"],
            answer=answer,
            citations=citations,
            intent=state["analysis"].intent if state["analysis"] else "qa",
            used_fallback=used_fallback,
            fallback_reason=state["fallback_reason"],
            retrieval_retries=state["retrieval_retries"],
            generation_retries=state["generation_retries"],
            attempted_queries=list(state["attempted_queries"]),
            grounding=state["grounding"],
            citation_validation=state["citation_validation"],
            retrieved_chunks=list(state["relevant_chunks"] or state["retrieved_chunks"]),
            trace=trace,
            conversation=updated_conversation,
        )
        return {
            "final_answer": answer,
            "verified_citations": citations,
            "conversation": updated_conversation,
            "response": response,
            "trace": trace,
        }
