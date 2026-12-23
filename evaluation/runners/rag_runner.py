"""End-to-end RAG evaluation runner (generation, grounding, citations, optional LLM judge)."""

from __future__ import annotations

import argparse
import os
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from backend.app.agent.llm import GeminiLLMProvider
from backend.app.core.config import AgentConfig, RAGConfig
from backend.app.rag.bm25 import BM25Retriever
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.hybrid import HybridRetriever
from backend.app.rag.models import MetadataFilter
from backend.app.rag.vector_store import FAISSVectorStore
from evaluation.datasets.loader import GoldenQAItem, compute_dataset_checksum, load_golden_qa
from evaluation.metrics.citations import score_citations
from evaluation.metrics.generation import (
    LLMJudgeEvaluator,
    score_generation_deterministic,
)
from evaluation.metrics.latency import measure_call, summarize_latencies
from evaluation.runners.common import (
    get_environment_metadata,
    load_corpus_chunks,
    load_eval_config,
    resolve_embedder,
    seed_reproducibility,
    write_csv_summary,
    write_json_report,
    write_markdown_report,
)


def _deterministic_oracle_answer(item: GoldenQAItem) -> str:
    """Returns golden expected answer strictly for validating metric/citation pipelines offline."""
    return item.expected_answer


def run_rag_evaluation(config_path: str | Path) -> dict[str, Any]:
    cfg = load_eval_config(config_path)
    seed_reproducibility(int(cfg["reproducibility"]["random_seed"]))
    workspace_id = str(cfg["reproducibility"]["workspace_id"])
    ds_cfg = cfg["dataset"]
    rag_eval_cfg = cfg.get("rag", {})
    llm_mode = rag_eval_cfg.get("llm_mode", "deterministic_oracle")
    judge_mode = rag_eval_cfg.get("judge_mode", "disabled")

    qa_path = Path(ds_cfg["golden_qa_path"])
    docs_dir = Path(ds_cfg["sample_documents_dir"])
    qa_items = load_golden_qa(qa_path)
    checksum = compute_dataset_checksum([qa_path, *sorted(docs_dir.glob("*.pdf"))])

    rag_cfg = RAGConfig(
        enable_ocr_fallback=False,
        extract_tables=True,
        enable_reranking=False,
        final_top_k=int(cfg["retrieval"]["top_k"]),
        rrf_k=int(cfg["retrieval"]["rrf_k"]),
        dense_weight=float(cfg["retrieval"]["dense_weight"]),
        bm25_weight=float(cfg["retrieval"]["bm25_weight"]),
    )
    chunks, corpus_pages, _timings = load_corpus_chunks(docs_dir, workspace_id=workspace_id, rag_config=rag_cfg)
    embedder = resolve_embedder(cfg)
    faiss_store = FAISSVectorStore(embedder)
    faiss_store.add_documents(chunks)
    bm25 = BM25Retriever()
    bm25.add_documents(chunks)
    retriever = HybridRetriever(faiss_store, bm25, config=rag_cfg)
    ctx_builder = ContextBuilder(rag_cfg)
    scoped_filter = MetadataFilter(workspace_id=workspace_id)

    live_llm = None
    if llm_mode == "live_gemini":
        if not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("llm_mode='live_gemini' requires GOOGLE_API_KEY to be set.")
        live_llm = GeminiLLMProvider(AgentConfig())

    judge = None
    if judge_mode == "live_gemini":
        if not os.getenv("GOOGLE_API_KEY"):
            raise RuntimeError("judge_mode='live_gemini' requires GOOGLE_API_KEY to be set.")
        judge = LLMJudgeEvaluator(GeminiLLMProvider(AgentConfig()))

    per_item: list[dict[str, Any]] = []
    latencies: list[float] = []
    det_faith: list[float] = []
    det_ans_rel: list[float] = []
    det_ctx_rel: list[float] = []
    det_complete: list[float] = []
    cit_correct: list[float] = []
    cit_prec: list[float] = []
    cit_rec: list[float] = []
    judge_faith: list[float] = []
    judge_rel: list[float] = []
    judge_failures = 0

    for item in qa_items:
        def _run_one(qa: GoldenQAItem = item):
            hits = retriever.retrieve(qa.question, filters=scoped_filter)
            built = ctx_builder.build(hits)
            if live_llm is not None:
                from backend.app.agent.prompts import (
                    build_answer_system_prompt,
                    build_answer_user_prompt,
                )

                answer = live_llm.generate(
                    system_prompt=build_answer_system_prompt("qa"),
                    user_prompt=build_answer_user_prompt(
                        question=qa.question,
                        context=built.formatted_context,
                    ),
                )
            else:
                answer = _deterministic_oracle_answer(qa)
            return hits, built, answer

        (hits, built, answer), elapsed_ms = measure_call(_run_one)
        latencies.append(elapsed_ms)

        gen_score = score_generation_deterministic(
            question=item.question,
            answer=answer,
            context=built.formatted_context,
            expected_key_facts=item.expected_key_facts,
            unanswerable=item.unanswerable,
        )
        cit_score = score_citations(
            answer=answer,
            retrieved_chunks=built.included_chunks,
            corpus_pages=corpus_pages,
            expected_citations=item.expected_citations,
            unanswerable=item.unanswerable,
        )

        det_faith.append(gen_score.faithfulness_lexical)
        det_ans_rel.append(gen_score.answer_relevancy_lexical)
        det_ctx_rel.append(gen_score.context_relevancy_lexical)
        if gen_score.fact_completeness is not None:
            det_complete.append(gen_score.fact_completeness)
        cit_correct.append(cit_score.citation_correctness)
        cit_prec.append(cit_score.citation_precision)
        cit_rec.append(cit_score.citation_recall)

        judge_dict = None
        if judge is not None:
            js = judge.score(question=item.question, context=built.formatted_context, answer=answer)
            judge_dict = asdict(js)
            if js.status == "ok" and js.faithfulness is not None and js.answer_relevancy is not None:
                judge_faith.append(js.faithfulness)
                judge_rel.append(js.answer_relevancy)
            else:
                judge_failures += 1

        per_item.append(
            {
                "qa_id": item.qa_id,
                "category": item.category,
                "unanswerable": item.unanswerable,
                "latency_ms": round(elapsed_ms, 3),
                "deterministic": asdict(gen_score),
                "citations": asdict(cit_score),
                "llm_judge": judge_dict,
            }
        )

    def _mean(vals: list[float]) -> float | None:
        return round(sum(vals) / float(len(vals)), 4) if vals else None

    run_id = f"rag_{uuid.uuid4().hex[:8]}"
    lat_summary = summarize_latencies(latencies)
    report: dict[str, Any] = {
        "run_id": run_id,
        "run_type": "rag_evaluation",
        "data_origin": "synthetic_golden_dataset",
        "llm_mode": llm_mode,
        "judge_mode": judge_mode,
        "dataset_version": ds_cfg["version"],
        "dataset_checksum_sha256": checksum,
        "qa_count": len(qa_items),
        "embedder_model": embedder.model_name,
        "environment": get_environment_metadata(),
        "config_snapshot": cfg,
        "aggregate": {
            "deterministic": {
                "faithfulness_lexical": _mean(det_faith),
                "answer_relevancy_lexical": _mean(det_ans_rel),
                "context_relevancy_lexical": _mean(det_ctx_rel),
                "fact_completeness": _mean(det_complete),
            },
            "citations": {
                "citation_correctness": _mean(cit_correct),
                "citation_precision": _mean(cit_prec),
                "citation_recall": _mean(cit_rec),
            },
            "llm_judge": {
                "status": "measured" if judge_faith else "not_measured",
                "faithfulness": _mean(judge_faith),
                "answer_relevancy": _mean(judge_rel),
                "failed_calls": judge_failures,
            },
            "latency": asdict(lat_summary),
        },
        "per_item": per_item,
    }

    reports_dir = Path(cfg["output"]["reports_dir"])
    write_json_report(reports_dir / "rag_latest.json", report)
    write_json_report(reports_dir / f"{run_id}.json", report)
    write_csv_summary(
        reports_dir / "rag_latest.csv",
        [
            {
                "qa_id": r["qa_id"],
                "category": r["category"],
                "faithfulness_lexical": r["deterministic"]["faithfulness_lexical"],
                "answer_relevancy_lexical": r["deterministic"]["answer_relevancy_lexical"],
                "fact_completeness": r["deterministic"]["fact_completeness"],
                "citation_correctness": r["citations"]["citation_correctness"],
                "citation_precision": r["citations"]["citation_precision"],
                "citation_recall": r["citations"]["citation_recall"],
                "context_consistency": r["citations"]["context_consistency"],
                "latency_ms": r["latency_ms"],
            }
            for r in per_item
        ],
    )

    agg = report["aggregate"]
    md = "\n".join(
        [
            f"# DocChat RAG & Citation Evaluation Report (`{run_id}`)",
            "",
            f"- **Dataset**: `{ds_cfg['version']}` (SHA-256: `{checksum[:16]}...`, **{len(qa_items)} QA items**, origin: **synthetic**)",
            f"- **LLM mode**: `{llm_mode}` | **LLM judge mode**: `{judge_mode}`",
            "- **Important note**: Deterministic oracle mode validates citation/metric wiring; it is **not** a live Gemini quality score.",
            "",
            "| Metric Group | Metric | Score |",
            "|---|---|---:|",
            f"| Deterministic | Faithfulness (lexical proxy) | {agg['deterministic']['faithfulness_lexical']} |",
            f"| Deterministic | Answer relevancy (lexical proxy) | {agg['deterministic']['answer_relevancy_lexical']} |",
            f"| Deterministic | Context relevancy (lexical proxy) | {agg['deterministic']['context_relevancy_lexical']} |",
            f"| Deterministic | Fact completeness | {agg['deterministic']['fact_completeness']} |",
            f"| Citations | Citation correctness (F1) | {agg['citations']['citation_correctness']} |",
            f"| Citations | Citation precision | {agg['citations']['citation_precision']} |",
            f"| Citations | Citation recall | {agg['citations']['citation_recall']} |",
            f"| LLM Judge | Faithfulness | {agg['llm_judge']['faithfulness'] if agg['llm_judge']['faithfulness'] is not None else 'Not measured'} |",
            f"| Latency | Median / P95 (ms) | {lat_summary.median_ms:.2f} / {lat_summary.p95_ms:.2f} |",
            "",
        ]
    )
    write_markdown_report(reports_dir / "rag_latest.md", md)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible DocChat RAG & citation evaluation.")
    parser.add_argument("--config", default="evaluation/configs/evaluation.yaml")
    args = parser.parse_args()
    report = run_rag_evaluation(args.config)
    print(f"Saved RAG report: {report['run_id']} ({report['qa_count']} items, llm_mode={report['llm_mode']})")


if __name__ == "__main__":
    main()
