# Evaluation & Benchmarking Report

DocChat ships a reproducible evaluation framework under `evaluation/` separating **deterministic metrics**, **optional LLM-as-a-judge metrics**, and **latency benchmarks**.

> **Transparency Notice:** All Stage 8 measurements below come from a **small synthetic corpus** (`synthetic_golden_v1.0`, 3 synthetic PDFs: `q2_financials.pdf`, `rag_architecture.pdf`, `security_handbook.pdf`, 9 chunks, 10 retrieval queries, 12 QA items) using **deterministic 384-dim hash embeddings** (`deterministic_hash_384`) and a **lexical reranker** (`deterministic_lexical_reranker_v1`). **Live Google Gemini generation and LLM-as-a-judge scores are NOT measured** because `GOOGLE_API_KEY` is unset in the local environment.

## Retrieval Evaluation (`retrieval_45874914`)

Dataset SHA-256: `7318d6fd4c3ce5e7...` | PostgreSQL: `measured_live_postgres_pgvector`

| Strategy | MRR | P@1 | P@3 | P@5 | R@5 | NDCG@5 | Hit@5 | Median (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_faiss` | 0.9000 | 0.8000 | 0.4667 | 0.2800 | 1.0000 | 0.9177 | 1.0000 | 0.04 | 2.44 |
| `bm25` | 0.9500 | 0.9000 | 0.4667 | 0.2800 | 1.0000 | 0.9546 | 1.0000 | 0.04 | 0.07 |
| `hybrid_rrf_faiss_bm25` | 0.9500 | 0.9000 | 0.4667 | 0.2800 | 1.0000 | 0.9546 | 1.0000 | 0.20 | 0.29 |
| `hybrid_rrf_faiss_bm25_rerank` | 0.9500 | 0.9000 | 0.4667 | 0.2800 | 1.0000 | 0.9546 | 1.0000 | 0.28 | 0.30 |
| `dense_pgvector` | 0.9000 | 0.8000 | 0.4667 | 0.2800 | 1.0000 | 0.9177 | 1.0000 | 1.43 | 2.71 |
| `postgres_fts` | 0.2000 | 0.2000 | 0.0667 | 0.0400 | 0.2000 | 0.2000 | 0.2000 | 1.12 | 1.85 |
| `hybrid_rrf_pgvector_fts` | 0.9500 | 0.9000 | 0.4667 | 0.2800 | 1.0000 | 0.9546 | 1.0000 | 2.60 | 3.59 |

**Key takeaway:** Standalone `postgres_fts` scored `0.2000` MRR because `websearch_to_tsquery` implicitly ANDs every query term (missing partial matches), whereas combining it with `pgvector` via RRF restored `0.9500` MRR.

## RAG & Citation Evaluation (`rag_5d6eac57`)

Dataset SHA-256: `a98e7b9c9fea18b3...` | LLM mode: `deterministic_oracle` | Judge mode: `disabled`

| Group | Metric | Score |
|---|---|---:|
| Deterministic | Faithfulness (lexical proxy) | `0.8667` |
| Deterministic | Answer relevancy (lexical proxy) | `0.4687` |
| Deterministic | Context relevancy (lexical proxy) | `0.4356` |
| Deterministic | Fact completeness | `0.9667` |
| Citations | Citation correctness (F1) | `1.0` |
| Citations | Citation precision | `1.0` |
| Citations | Citation recall | `1.0` |
| LLM Judge | Faithfulness | **Not measured** |
| Latency | Median / P95 (ms) | `0.42 / 62.59` |

*Oracle mode verifies metric and citation wiring; it is **not** a real Gemini quality benchmark.*

## Performance Benchmark (`bench_10304ae7`)

9 chunks, 20 iterations, 3 warmup | Ingestion: `200.13 ms` extract, `0.62 ms` chunk, `3.87 ms` embed, peak `7,445.1 KiB`.

| Operation | Mean (ms) | Median (ms) | P95 (ms) | Throughput (ops/s) |
|---|---:|---:|---:|---:|
| `faiss_vector_search` | 0.036 | 0.036 | 0.038 | 27,447.5 |
| `bm25_lexical_search` | 0.036 | 0.036 | 0.037 | 27,884.4 |
| `hybrid_faiss_bm25` | 0.196 | 0.191 | 0.220 | 5,089.6 |
| `hybrid_faiss_bm25_rerank` | 0.256 | 0.256 | 0.258 | 3,903.8 |
| `pgvector_cosine_search` | 1.405 | 1.357 | 1.674 | 711.6 |
| `postgres_fts_search` | 0.981 | 0.953 | 1.093 | 1,019.5 |
| `hybrid_pgvector_fts` | 2.584 | 2.456 | 3.323 | 387.0 |

*Do not extrapolate FAISS vs pgvector superiority from a 9-chunk synthetic corpus; real production comparisons require 10k–1M+ vectors, concurrent clients, and tuned HNSW `ef_search`.*

## Reproducing Runs

```bash
python -m evaluation.datasets.build_sample_pdfs
python -m evaluation.runners.retrieval_runner --config evaluation/configs/evaluation.yaml
python -m evaluation.runners.rag_runner --config evaluation/configs/evaluation.yaml
python -m evaluation.runners.benchmark_runner --config evaluation/configs/evaluation.yaml
```

Reports persist as JSON, CSV, and Markdown under `evaluation/reports/` and render live inside the Streamlit Evaluation view.
