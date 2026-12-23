# DocChat Performance Benchmark Report (`bench_10304ae7`)

- **Corpus**: `synthetic_golden_v1.0` (9 chunks, 20 iterations, 3 warmup)
- **Embedder**: `deterministic_hash_384` | **PostgreSQL**: `measured_live_postgres_pgvector`
- **Ingestion**: `200.13 ms` extract, `0.62 ms` chunk, `3.87 ms` embed, peak `7445.1 KiB`

| Operation | Mean (ms) | Median (ms) | P95 (ms) | Throughput (ops/s) |
|---|---:|---:|---:|---:|
| `faiss_vector_search` | 0.036 | 0.036 | 0.038 | 27447.5 |
| `bm25_lexical_search` | 0.036 | 0.036 | 0.037 | 27884.4 |
| `hybrid_faiss_bm25` | 0.196 | 0.191 | 0.220 | 5089.6 |
| `hybrid_faiss_bm25_rerank` | 0.256 | 0.256 | 0.258 | 3903.8 |
| `pgvector_cosine_search` | 1.405 | 1.357 | 1.674 | 711.6 |
| `postgres_fts_search` | 0.981 | 0.953 | 1.093 | 1019.5 |
| `hybrid_pgvector_fts` | 2.584 | 2.456 | 3.323 | 387.0 |

> Measured on a small synthetic corpus (3 PDFs). Do not extrapolate absolute superiority between FAISS and pgvector without large-scale production load testing.
