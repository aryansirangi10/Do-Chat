# DocChat Evaluation & Benchmarking Guide

All datasets in `evaluation/datasets/` are **explicitly synthetic** fixtures created for reproducible evaluation and regression testing. They are **not** real customer data.

## Structure

- `configs/evaluation.yaml` — versioned configuration (`seed`, `top_k`, `rrf_k`, weights, embedder, LLM/judge modes).
- `datasets/build_sample_pdfs.py` — deterministically builds 3 multi-page PDFs (`security_handbook.pdf`, `q2_financials.pdf`, `rag_architecture.pdf`) with fixed creation date `2026-01-01T00:00:00Z`.
- `datasets/retrieval_ground_truth.jsonl` — 10 queries with page-level graded relevance (`0/1/2`).
- `datasets/golden_qa.jsonl` — 12 QA items spanning `direct_factual`, `multi_page`, `multi_chunk`, `table`, `multi_pdf`, `ambiguous`, `citation_verification`, and `unanswerable`.
- `metrics/` — retrieval (`P@K`, `R@K`, `MRR`, `NDCG@K`, `Hit@K`), generation (deterministic lexical proxies + separate optional `LLMJudgeEvaluator`), citation accuracy/precision/recall, and latency/memory stats.
- `runners/` — reproducible CLI runners persisting JSON, CSV, Markdown, dataset SHA-256 checksum, config snapshot, and hardware metadata under `evaluation/reports/`.

## Metric Formulas

- **Precision@K**: `|Relevant ∩ TopK| / K`
- **Recall@K**: `|Relevant ∩ TopK| / |Relevant|` (computed on unique canonical `filename:pN` keys so duplicate chunks from one page cannot inflate Recall above `1.0`)
- **MRR**: mean of `1 / rank_first_relevant` (`0` if none found)
- **NDCG@K**: `DCG@K / IDCG@K` with `DCG@K = Σ (2^rel_i - 1) / log2(i + 1)`
- **Hit Rate@K**: fraction of queries with at least 1 relevant page in top K

## Running Evaluations

```bash
cd /Users/arya/gitdemo/dochat
source .venv/bin/activate

# 1. Generate deterministic synthetic PDFs
python -m evaluation.datasets.build_sample_pdfs

# 2. Retrieval evaluation (FAISS, BM25, Hybrid RRF, Rerank, + live pgvector/FTS if reachable)
python -m evaluation.runners.retrieval_runner --config evaluation/configs/evaluation.yaml

# 3. End-to-end RAG & citation evaluation
python -m evaluation.runners.rag_runner --config evaluation/configs/evaluation.yaml

# 4. Latency & peak-memory benchmark
python -m evaluation.runners.benchmark_runner --config evaluation/configs/evaluation.yaml
```

## Interpreting Results & Limitations

- Offline default mode uses `deterministic_hash_384` embeddings and `deterministic_lexical_reranker_v1` so CI runs stay fast and reproducible without network downloads.
- `rag_runner` default `llm_mode: deterministic_oracle` verifies citation/metric pipelines; it is **not** a live Gemini quality measurement.
- **LLM-as-a-judge**: always recorded separately from deterministic metrics with explicit prompt version (`rag_judge_v1.0`) and model name; failed judge calls return `status="failed"` and `None` scores (never silently coerced to passing scores).
- Live Gemini evaluation is isolated in `.github/workflows/eval-live-llm.yml` (`workflow_dispatch` only) so normal CI never incurs API spend.
