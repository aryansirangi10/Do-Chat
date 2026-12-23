"""Reproducible retrieval evaluation runner comparing vector, BM25, FTS, Hybrid RRF, and rerank."""

from __future__ import annotations

import argparse
import os
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from sqlalchemy import text

from backend.app.core.config import DatabaseConfig, RAGConfig
from backend.app.db.session import DatabaseManager
from backend.app.rag.bm25 import BM25Retriever
from backend.app.rag.hybrid import HybridRetriever
from backend.app.rag.models import MetadataFilter
from backend.app.rag.pgvector_store import PgVectorStore
from backend.app.rag.postgres_fts import PostgresFullTextRetriever
from backend.app.rag.vector_store import FAISSVectorStore
from evaluation.datasets.loader import compute_dataset_checksum, load_retrieval_ground_truth
from evaluation.metrics.latency import measure_call, summarize_latencies
from evaluation.metrics.retrieval import aggregate_retrieval_scores, score_retrieval_query
from evaluation.runners.common import (
    get_environment_metadata,
    load_corpus_chunks,
    load_eval_config,
    resolve_embedder,
    resolve_reranker,
    seed_reproducibility,
    write_csv_summary,
    write_json_report,
    write_markdown_report,
)


def _eval_strategy(
    name: str,
    retrieve_fn,
    dataset,
    *,
    k_values: list[int],
) -> dict[str, Any]:
    per_query = []
    latencies = []
    for item in dataset:
        hits, elapsed_ms = measure_call(lambda q=item.question: retrieve_fn(q))
        latencies.append(elapsed_ms)
        per_query.append(
            score_retrieval_query(
                query_id=item.query_id,
                category=item.category,
                hits=hits,
                graded_relevance=item.graded_relevance,
                k_values=k_values,
                latency_ms=elapsed_ms,
            )
        )
    agg = aggregate_retrieval_scores(per_query, k_values=k_values)
    lat = summarize_latencies(latencies)
    return {
        "strategy": name,
        "metrics": agg,
        "latency": asdict(lat),
        "per_query": [asdict(q) for q in per_query],
    }


def run_retrieval_evaluation(config_path: str | Path) -> dict[str, Any]:
    cfg = load_eval_config(config_path)
    seed_reproducibility(int(cfg["reproducibility"]["random_seed"]))
    workspace_id = str(cfg["reproducibility"]["workspace_id"])
    ret_cfg = cfg["retrieval"]
    top_k = int(ret_cfg["top_k"])
    k_values = [int(k) for k in ret_cfg["k_values"]]
    rrf_k = int(ret_cfg["rrf_k"])
    dense_w = float(ret_cfg["dense_weight"])
    bm25_w = float(ret_cfg["bm25_weight"])

    ds_cfg = cfg["dataset"]
    gt_path = Path(ds_cfg["retrieval_ground_truth_path"])
    docs_dir = Path(ds_cfg["sample_documents_dir"])
    dataset = load_retrieval_ground_truth(gt_path)
    checksum_files = [gt_path, *sorted(docs_dir.glob("*.pdf"))]
    checksum = compute_dataset_checksum(checksum_files)

    rag_cfg = RAGConfig(
        enable_ocr_fallback=False,
        extract_tables=True,
        enable_reranking=False,
        rrf_k=rrf_k,
        dense_weight=dense_w,
        bm25_weight=bm25_w,
        final_top_k=top_k,
        dense_top_k=top_k * 2,
        bm25_top_k=top_k * 2,
        hybrid_top_k=top_k * 2,
    )
    chunks, _corpus_pages, ingest_timings = load_corpus_chunks(docs_dir, workspace_id=workspace_id, rag_config=rag_cfg)
    embedder = resolve_embedder(cfg)
    reranker = resolve_reranker()
    scoped_filter = MetadataFilter(workspace_id=workspace_id)

    # Local FAISS + BM25 strategies
    faiss_store = FAISSVectorStore(embedder)
    faiss_store.add_documents(chunks)
    bm25 = BM25Retriever()
    bm25.add_documents(chunks)
    hybrid_faiss = HybridRetriever(faiss_store, bm25, config=rag_cfg)
    hybrid_faiss_rerank = HybridRetriever(
        faiss_store,
        bm25,
        reranker=reranker,
        config=RAGConfig(**{**rag_cfg.model_dump(), "enable_reranking": True}),
    )

    strategies: list[dict[str, Any]] = [
        _eval_strategy(
            "dense_faiss",
            lambda q: faiss_store.search(q, top_k=top_k, filters=scoped_filter),
            dataset,
            k_values=k_values,
        ),
        _eval_strategy(
            "bm25",
            lambda q: bm25.search(q, top_k=top_k, filters=scoped_filter),
            dataset,
            k_values=k_values,
        ),
        _eval_strategy(
            "hybrid_rrf_faiss_bm25",
            lambda q: hybrid_faiss.retrieve(q, filters=scoped_filter, top_k=top_k, use_reranker=False),
            dataset,
            k_values=k_values,
        ),
        _eval_strategy(
            "hybrid_rrf_faiss_bm25_rerank",
            lambda q: hybrid_faiss_rerank.retrieve(q, filters=scoped_filter, top_k=top_k, use_reranker=True),
            dataset,
            k_values=k_values,
        ),
    ]

    postgres_status = "disabled"
    if ret_cfg.get("enable_postgres_comparison", False):
        pg_url = os.getenv(ret_cfg.get("postgres_url_env", "DOCHAT_TEST_DB_URL")) or ret_cfg.get("default_postgres_url")
        if pg_url:
            db_mgr = DatabaseManager(
                DatabaseConfig(
                    enabled=True,
                    url=pg_url,
                    embedding_dimension=int(ret_cfg.get("embedding_dimension", 384)),
                    pool_size=2,
                    max_overflow=2,
                )
            )
            if db_mgr.ping():
                postgres_status = "measured_live_postgres_pgvector"
                try:
                    with db_mgr.engine.begin() as conn:
                        conn.execute(text("TRUNCATE TABLE messages, conversations, document_chunks, documents, users, workspaces CASCADE"))
                    pg_store = PgVectorStore(db_manager=db_mgr, embedding_provider=embedder)
                    fts = PostgresFullTextRetriever(db_manager=db_mgr)
                    pg_store.add_documents(chunks)
                    hybrid_pg = HybridRetriever(pg_store, fts, config=rag_cfg)
                    strategies.extend(
                        [
                            _eval_strategy(
                                "dense_pgvector",
                                lambda q: pg_store.search(q, top_k=top_k, filters=scoped_filter),
                                dataset,
                                k_values=k_values,
                            ),
                            _eval_strategy(
                                "postgres_fts",
                                lambda q: fts.search(q, top_k=top_k, filters=scoped_filter),
                                dataset,
                                k_values=k_values,
                            ),
                            _eval_strategy(
                                "hybrid_rrf_pgvector_fts",
                                lambda q: hybrid_pg.retrieve(q, filters=scoped_filter, top_k=top_k, use_reranker=False),
                                dataset,
                                k_values=k_values,
                            ),
                        ]
                    )
                finally:
                    with db_mgr.engine.begin() as conn:
                        conn.execute(text("TRUNCATE TABLE messages, conversations, document_chunks, documents, users, workspaces CASCADE"))
                    db_mgr.dispose()
            else:
                postgres_status = "unreachable_skipped"
                db_mgr.dispose()

    run_id = f"retrieval_{uuid.uuid4().hex[:8]}"
    report: dict[str, Any] = {
        "run_id": run_id,
        "run_type": "retrieval_evaluation",
        "data_origin": "synthetic_golden_dataset",
        "dataset_version": ds_cfg["version"],
        "dataset_checksum_sha256": checksum,
        "query_count": len(dataset),
        "chunk_count": len(chunks),
        "embedder_model": embedder.model_name,
        "reranker_model": reranker.model_name,
        "postgres_status": postgres_status,
        "environment": get_environment_metadata(),
        "ingestion_timings": ingest_timings,
        "config_snapshot": cfg,
        "strategies": strategies,
    }

    reports_dir = Path(cfg["output"]["reports_dir"])
    write_json_report(reports_dir / "retrieval_latest.json", report)
    write_json_report(reports_dir / f"{run_id}.json", report)

    csv_rows = [
        {
            "strategy": s["strategy"],
            "mrr": s["metrics"].get("mrr", 0.0),
            "precision@1": s["metrics"].get("precision@1", 0.0),
            "precision@3": s["metrics"].get("precision@3", 0.0),
            "precision@5": s["metrics"].get("precision@5", 0.0),
            "recall@3": s["metrics"].get("recall@3", 0.0),
            "recall@5": s["metrics"].get("recall@5", 0.0),
            "ndcg@5": s["metrics"].get("ndcg@5", 0.0),
            "hit_rate@5": s["metrics"].get("hit_rate@5", 0.0),
            "median_ms": s["latency"]["median_ms"],
            "p95_ms": s["latency"]["p95_ms"],
        }
        for s in strategies
    ]
    write_csv_summary(reports_dir / "retrieval_latest.csv", csv_rows)

    md_lines = [
        f"# DocChat Retrieval Evaluation Report (`{run_id}`)",
        "",
        f"- **Dataset**: `{ds_cfg['version']}` (SHA-256: `{checksum[:16]}...`, **{len(dataset)} queries**, **{len(chunks)} chunks**, origin: **synthetic**)",
        f"- **Embedder**: `{embedder.model_name}`",
        f"- **Reranker**: `{reranker.model_name}`",
        f"- **PostgreSQL status**: `{postgres_status}`",
        "",
        "| Strategy | MRR | P@1 | P@3 | P@5 | R@5 | NDCG@5 | Hit@5 | Median (ms) | P95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in csv_rows:
        md_lines.append(
            f"| `{r['strategy']}` | {r['mrr']:.4f} | {r['precision@1']:.4f} | {r['precision@3']:.4f} | "
            f"{r['precision@5']:.4f} | {r['recall@5']:.4f} | {r['ndcg@5']:.4f} | {r['hit_rate@5']:.4f} | "
            f"{r['median_ms']:.2f} | {r['p95_ms']:.2f} |"
        )
    write_markdown_report(reports_dir / "retrieval_latest.md", "\n".join(md_lines) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible DocChat retrieval evaluation.")
    parser.add_argument("--config", default="evaluation/configs/evaluation.yaml")
    args = parser.parse_args()
    report = run_retrieval_evaluation(args.config)
    print(f"Saved retrieval report: {report['run_id']} ({len(report['strategies'])} strategies)")


if __name__ == "__main__":
    main()
