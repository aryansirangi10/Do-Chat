"""Unit & regression tests for Stage 8 dataset validation, metrics, LLM judge, and runners."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from backend.app.rag.models import ChunkDocument, RetrievedChunk
from evaluation.dashboard.report_loader import load_latest_reports
from evaluation.datasets.loader import (
    compute_dataset_checksum,
    load_golden_qa,
    load_retrieval_ground_truth,
)
from evaluation.metrics.citations import score_citations
from evaluation.metrics.generation import LLMJudgeEvaluator, score_generation_deterministic
from evaluation.metrics.latency import summarize_latencies
from evaluation.metrics.retrieval import (
    aggregate_retrieval_scores,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_retrieval_query,
)


class _FakeJudgeLLM:
    def __init__(self, responses: list[str | Exception]) -> None:
        self._responses = list(responses)

    @property
    def model_name(self) -> str:
        return "fake-judge-v1"

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def stream(self, *, system_prompt: str, user_prompt: str) -> Iterator[str]:
        yield self.generate(system_prompt=system_prompt, user_prompt=user_prompt)


def _hit(filename: str, page: int, rank: int, chunk_idx: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=ChunkDocument(
            chunk_id=f"{filename}:p{page}:c{chunk_idx}",
            doc_id=filename,
            content=f"content from {filename} page {page}",
            source_filename=filename,
            page_number=page,
            chunk_index=chunk_idx,
        ),
        score=1.0 / rank,
        retriever="hybrid_rrf",
        rank=rank,
    )


def test_golden_datasets_validate_and_checksum_is_stable() -> None:
    ret_path = Path("evaluation/datasets/retrieval_ground_truth.jsonl")
    qa_path = Path("evaluation/datasets/golden_qa.jsonl")
    ret_items = load_retrieval_ground_truth(ret_path)
    qa_items = load_golden_qa(qa_path)

    assert len(ret_items) >= 10
    assert len(qa_items) >= 12
    assert any(item.unanswerable for item in qa_items)
    assert all(item.origin == "synthetic_authored_for_evaluation" for item in ret_items)
    assert compute_dataset_checksum([ret_path, qa_path]) == compute_dataset_checksum([qa_path, ret_path])


def test_retrieval_metrics_exact_math_and_page_deduplication() -> None:
    retrieved = ["a.pdf:p1", "b.pdf:p2", "a.pdf:p3", "c.pdf:p1"]
    relevant = {"a.pdf:p1", "a.pdf:p3"}
    graded = {"a.pdf:p1": 2, "a.pdf:p3": 1}

    assert precision_at_k(retrieved, relevant, 2) == pytest.approx(0.5)
    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(1.0)
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(1.0)
    assert hit_rate_at_k(retrieved, relevant, 1) == pytest.approx(1.0)
    assert hit_rate_at_k(["x.pdf:p1"], relevant, 1) == pytest.approx(0.0)
    assert 0.0 < ndcg_at_k(retrieved, graded, 3) <= 1.0

    # Duplicate chunks from same page must not inflate Recall above 1.0.
    hits = [_hit("a.pdf", 1, 1, 0), _hit("a.pdf", 1, 2, 1), _hit("a.pdf", 3, 3, 0)]
    q_score = score_retrieval_query(
        query_id="q1",
        category="multi_page",
        hits=hits,
        graded_relevance=graded,
        k_values=[1, 3],
    )
    assert q_score.recall_at_k[3] == pytest.approx(1.0)
    agg = aggregate_retrieval_scores([q_score], k_values=[1, 3])
    assert agg["recall@3"] == pytest.approx(1.0)


def test_deterministic_generation_and_unanswerable_hallucination_detection() -> None:
    context = "Quarterly revenue reached 145 million USD with 24% operating margin."
    good = score_generation_deterministic(
        question="What was quarterly revenue and margin?",
        answer="Quarterly revenue reached 145 million USD with 24% margin [q2.pdf, p. 1].",
        context=context,
        expected_key_facts=["145 million", "24%"],
        unanswerable=False,
    )
    assert good.fact_completeness == 1.0
    assert good.hallucination_indicators == []

    bad = score_generation_deterministic(
        question="What was quarterly revenue?",
        answer="Revenue was 999 million USD.",
        context=context,
        expected_key_facts=["145 million"],
        unanswerable=False,
    )
    assert "unsupported_number:999" in bad.hallucination_indicators

    refused_ok = score_generation_deterministic(
        question="What was CEO bonus?",
        answer="The uploaded documents do not contain enough information to answer this question.",
        context=context,
        expected_key_facts=[],
        unanswerable=True,
    )
    assert refused_ok.refusal_correct is True
    assert refused_ok.hallucination_indicators == []

    answered_unans = score_generation_deterministic(
        question="What was CEO bonus?",
        answer="The CEO received 5 million dollars.",
        context=context,
        expected_key_facts=[],
        unanswerable=True,
    )
    assert answered_unans.refusal_correct is False
    assert "answered_unanswerable_question" in answered_unans.hallucination_indicators


def test_llm_judge_rubric_retry_and_honest_failure() -> None:
    judge = LLMJudgeEvaluator(
        _FakeJudgeLLM(
            [
                "not json at all",
                json.dumps(
                    {
                        "faithfulness": 0.9,
                        "answer_relevancy": 0.85,
                        "context_relevancy": 0.8,
                        "rationale": "Grounded.",
                    }
                ),
            ]
        ),
        max_retries=1,
    )
    res = judge.score(question="Q", context="C", answer="A")
    assert res.status == "ok"
    assert res.faithfulness == pytest.approx(0.9)

    failing = LLMJudgeEvaluator(_FakeJudgeLLM([RuntimeError("boom"), RuntimeError("boom")]), max_retries=1)
    fail_res = failing.score(question="Q", context="C", answer="A")
    assert fail_res.status == "failed"
    assert fail_res.faithfulness is None
    assert fail_res.answer_relevancy is None


def test_citation_metrics_distinguish_invalid_missing_and_unsupported() -> None:
    corpus_pages = {"a.pdf": {1, 2}, "b.pdf": {1}}
    retrieved = [_hit("a.pdf", 1, 1)]

    score = score_citations(
        answer="Fact one [a.pdf, p. 1], wrong page [a.pdf, p. 9], outside ctx [b.pdf, p. 1].",
        retrieved_chunks=retrieved,
        corpus_pages=corpus_pages,
        expected_citations=["a.pdf:p1", "a.pdf:p2"],
    )
    assert score.invalid_citations == ["[a.pdf, p. 9]"]
    assert score.unsupported_citations == ["[b.pdf, p. 1]"]
    assert score.missing_citations == ["a.pdf:p2"]
    assert score.page_accuracy < 1.0
    assert score.context_consistency < 1.0


def test_latency_summary_and_report_loader_missing_dir(tmp_path) -> None:
    summary = summarize_latencies([10.0, 20.0, 30.0, 40.0, 100.0])
    assert summary.count == 5
    assert summary.median_ms == pytest.approx(30.0)
    assert summary.p95_ms == pytest.approx(100.0)
    assert summary.throughput_ops_per_sec > 0.0

    missing = load_latest_reports(tmp_path)
    assert missing == {"retrieval": None, "rag": None, "benchmark": None}
