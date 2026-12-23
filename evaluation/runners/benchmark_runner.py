"""Latency, throughput, and peak memory benchmark runner (FAISS vs pgvector, BM25 vs FTS)."""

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
from evaluation.datasets.loader import load_retrieval_ground_truth
from evaluation.metrics.latency import measure_call, measure_with_peak_memory, summarize_latencies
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


def _bench_loop(fn, *, iterations: int, warmup: int) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(iterations):
        _, ms = measure_call(fn)
        samples.append(ms)
    return asdict(summarize_latencies(samples))


def run_benchmark(config_path: str | Path) -> dict[str, Any]:
    cfg = load_eval_config(config_path)
    seed_reproducibility(int(cfg["reproducibility"]["random_seed"]))
    workspace_id = str(cfg["reproducibility"]["workspace_id"])
    iterations = int(cfg["benchmark"]["iterations"])
    warmup = int(cfg["benchmark"]["warmup_iterations"])
    top_k = int(cfg["retrieval"]["top_k"])
    ds_cfg = cfg["dataset"]
    docs_dir = Path(ds_cfg["sample_documents_dir"])
    queries = [item.question for item in load_retrieval_ground_truth(ds_cfg["retrieval_ground_truth_path"])]
    sample_query = queries[0]
    scoped_filter = MetadataFilter(workspace_id=workspace_id)

    rag_cfg = RAGConfig(enable_ocr_fallback=False, extract_tables=True, enable_reranking=False, final_top_k=top_k)
    (chunks, _pages, ingest_timings), ingest_ms, ingest_peak_kb = measure_with_peak_memory(
        lambda: load_corpus_chunks(docs_dir, workspace_id=workspace_id, rag_config=rag_cfg)
    )
    embedder = resolve_embedder(cfg)
    reranker = resolve_reranker()

    _, embed_ms, embed_peak_kb = measure_with_peak_memory(
        lambda: embedder.embed_documents([c.content for c in chunks])
    )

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

    benchmarks: dict[str, dict[str, Any]] = {
        "faiss_vector_search": _bench_loop(
            lambda: faiss_store.search(sample_query, top_k=top_k, filters=scoped_filter),
            iterations=iterations,
            warmup=warmup,
        ),
        "bm25_lexical_search": _bench_loop(
            lambda: bm25.search(sample_query, top_k=top_k, filters=scoped_filter),
            iterations=iterations,
            warmup=warmup,
        ),
        "hybrid_faiss_bm25": _bench_loop(
            lambda: hybrid_faiss.retrieve(sample_query, filters=scoped_filter, top_k=top_k, use_reranker=False),
            iterations=iterations,
            warmup=warmup,
        ),
        "hybrid_faiss_bm25_rerank": _bench_loop(
            lambda: hybrid_faiss_rerank.retrieve(sample_query, filters=scoped_filter, top_k=top_k, use_reranker=True),
            iterations=iterations,
            warmup=warmup,
        ),
    }

    postgres_status = "disabled"
    if cfg["retrieval"].get("enable_postgres_comparison", False):
        pg_url = os.getenv(cfg["retrieval"].get("postgres_url_env", "DOCHAT_TEST_DB_URL")) or cfg["retrieval"].get("default_postgres_url")
        if pg_url:
            db_mgr = DatabaseManager(
                DatabaseConfig(
                    enabled=True,
                    url=pg_url,
                    embedding_dimension=int(cfg["retrieval"].get("embedding_dimension", 384)),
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

                    benchmarks["pgvector_cosine_search"] = _bench_loop(
                        lambda: pg_store.search(sample_query, top_k=top_k, filters=scoped_filter),
                        iterations=iterations,
                        warmup=warmup,
                    )
                    benchmarks["postgres_fts_search"] = _bench_loop(
                        lambda: fts.search(sample_query, top_k=top_k, filters=scoped_filter),
                        iterations=iterations,
                        warmup=warmup,
                    )
                    benchmarks["hybrid_pgvector_fts"] = _bench_loop(
                        lambda: hybrid_pg.retrieve(sample_query, filters=scoped_filter, top_k=top_k, use_reranker=False),
                        iterations=iterations,
                        warmup=warmup,
                    )
                finally:
                    with db_mgr.engine.begin() as conn:
                        conn.execute(text("TRUNCATE TABLE messages, conversations, document_chunks, documents, users, workspaces CASCADE"))
                    db_mgr.dispose()
            else:
                postgres_status = "unreachable_skipped"
                db_mgr.dispose()

    run_id = f"bench_{uuid.uuid4().hex[:8]}"
    report: dict[str, Any] = {
        "run_id": run_id,
        "run_type": "performance_benchmark",
        "dataset_version": ds_cfg["version"],
        "chunk_count": len(chunks),
        "iterations": iterations,
        "warmup_iterations": warmup,
        "embedder_model": embedder.model_name,
        "embedding_dimension": int(cfg["retrieval"].get("embedding_dimension", 384)),
        "postgres_status": postgres_status,
        "environment": get_environment_metadata(),
        "ingestion": {
            **ingest_timings,
            "total_ingest_ms": round(ingest_ms, 3),
            "peak_memory_kib": ingest_peak_kb,
            "embedding_total_ms": round(embed_ms, 3),
            "embedding_peak_memory_kib": embed_peak_kb,
        },
        "benchmarks": benchmarks,
        "caveat": (
            "Measured on a small synthetic corpus (3 PDFs). Do not extrapolate absolute "
            "superiority between FAISS and pgvector without large-scale production load testing."
        ),
    }

    reports_dir = Path(cfg["output"]["reports_dir"])
    write_json_report(reports_dir / "benchmark_latest.json", report)
    write_json_report(reports_dir / f"{run_id}.json", report)

    rows = [{"operation": name, **stats} for name, stats in benchmarks.items()]
    write_csv_summary(reports_dir / "benchmark_latest.csv", rows)

    md_lines = [
        f"# DocChat Performance Benchmark Report (`{run_id}`)",
        "",
        f"- **Corpus**: `{ds_cfg['version']}` ({len(chunks)} chunks, {iterations} iterations, {warmup} warmup)",
        f"- **Embedder**: `{embedder.model_name}` | **PostgreSQL**: `{postgres_status}`",
        f"- **Ingestion**: `{ingest_timings['extraction_ms']:.2f} ms` extract, `{ingest_timings['chunking_ms']:.2f} ms` chunk, `{embed_ms:.2f} ms` embed, peak `{ingest_peak_kb:.1f} KiB`",
        "",
        "| Operation | Mean (ms) | Median (ms) | P95 (ms) | Throughput (ops/s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['operation']}` | {r['mean_ms']:.3f} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} | {r['throughput_ops_per_sec']:.1f} |"
        )
    md_lines.extend(["", f"> {report['caveat']}", ""])
    write_markdown_report(reports_dir / "benchmark_latest.md", "\n".join(md_lines))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DocChat retrieval & ingestion benchmarks.")
    parser.add_argument("--config", default="evaluation/configs/evaluation.yaml")
    args = parser.parse_args()
    report = run_benchmark(args.config)
    print(f"Saved benchmark report: {report['run_id']} ({len(report['benchmarks'])} ops)")


if __name__ == "__main__":
    main()
