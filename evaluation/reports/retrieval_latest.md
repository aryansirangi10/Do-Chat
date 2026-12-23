# DocChat Retrieval Evaluation Report (`retrieval_45874914`)

- **Dataset**: `synthetic_golden_v1.0` (SHA-256: `7318d6fd4c3ce5e7...`, **10 queries**, **9 chunks**, origin: **synthetic**)
- **Embedder**: `deterministic_hash_384`
- **Reranker**: `deterministic_lexical_reranker_v1`
- **PostgreSQL status**: `measured_live_postgres_pgvector`

| Strategy | MRR | P@1 | P@3 | P@5 | R@5 | NDCG@5 | Hit@5 | Median (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense_faiss` | 0.9000 | 0.8000 | 0.4667 | 0.2800 | 1.0000 | 0.9177 | 1.0000 | 0.04 | 2.44 |
| `bm25` | 0.9500 | 0.9000 | 0.4667 | 0.2800 | 1.0000 | 0.9546 | 1.0000 | 0.04 | 0.07 |
| `hybrid_rrf_faiss_bm25` | 0.9500 | 0.9000 | 0.4667 | 0.2800 | 1.0000 | 0.9546 | 1.0000 | 0.20 | 0.29 |
| `hybrid_rrf_faiss_bm25_rerank` | 0.9500 | 0.9000 | 0.4667 | 0.2800 | 1.0000 | 0.9546 | 1.0000 | 0.28 | 0.30 |
| `dense_pgvector` | 0.9000 | 0.8000 | 0.4667 | 0.2800 | 1.0000 | 0.9177 | 1.0000 | 1.43 | 2.71 |
| `postgres_fts` | 0.2000 | 0.2000 | 0.0667 | 0.0400 | 0.2000 | 0.2000 | 0.2000 | 1.12 | 1.85 |
| `hybrid_rrf_pgvector_fts` | 0.9500 | 0.9000 | 0.4667 | 0.2800 | 1.0000 | 0.9546 | 1.0000 | 2.60 | 3.59 |
