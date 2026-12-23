# Advanced RAG Pipeline & LangGraph Workflow

DocChat separates **offline/upload ingestion**, **hybrid retrieval**, and **conditional agent verification** into independently testable modules under `backend/app/rag/` and `backend/app/agent/`.

## Ingestion & Retrieval Pipeline

```mermaid
flowchart TD
    Upload["Uploaded PDF Bytes"] --> Val["validation.py\nSize · Magic Bytes · Encryption · Page Cap · Filename Sanitization · SHA-256"]
    Val --> Extract["pdf_loader.py\npypdf text + pdfplumber tables + optional Tesseract OCR fallback"]
    Extract --> Clean["cleaner.py\nUnicode NFC normalization · whitespace cleanup · blank-page tracking"]
    Clean --> Chunk["chunker.py\nRecursive or Semantic Chunking\nPreserves source_filename, page_number, chunk_index, content_type, workspace_id"]
    Chunk --> Store["Vector Store (VectorStoreProtocol)\nFAISSVectorStore (local/dev) OR PgVectorStore (production)"]
    Chunk --> Lex["Lexical Index\nBM25Retriever (local/dev) OR PostgresFTS (production)"]

    Query["User Query + Workspace MetadataFilter"] --> Hybrid["hybrid.py\nDense Search + Lexical Search → Weighted Reciprocal Rank Fusion (RRF)"]
    Store --> Hybrid
    Lex --> Hybrid
    Hybrid --> Dedup["Deduplication\nExact hash + Jaccard near-duplicate filter (default 0.85)"]
    Dedup --> Rerank["reranker.py\nOptional CrossEncoder (ms-marco-MiniLM-L-6-v2)"]
    Rerank --> Ctx["context_builder.py\ntiktoken (cl100k_base) budget enforcement (default 3000 tokens)"]
```

### Key Stage 2 Design Choices

- **Lazy model initialization**: `HuggingFaceEmbeddingsProvider` and `CrossEncoderReranker` load weights only on first inference call so API startup and tests stay fast.
- **No untrusted pickle deserialization**: Local FAISS persistence avoids insecure pickle loading patterns; production stores normalized vectors in PostgreSQL `pgvector`.
- **Graceful optional dependencies**: Missing `tesseract-ocr` / `pdf2image` or `pdfplumber` table errors emit structured warnings instead of crashing PDF ingestion.
- **Configurable score fusion**: `RRF(d) = Σ weight_i / (rrf_k + rank_i(d))` with defaults `rrf_k=60`, `dense_weight=0.6`, `bm25_weight=0.4` (`DOCHAT_*` env vars).
- **Strict tenant metadata filtering**: `apply_chunk_filters()` applies `workspace_id`, `doc_ids`, `source_filenames`, `page_numbers`, `content_types`, and custom JSONB predicates in SQL *before* returning candidates.

### BM25 vs PostgreSQL Full-Text Search Trade-offs

| Property | `BM25Retriever` (in-memory) | `PostgresFTS` (`websearch_to_tsquery`) |
|---|---|---|
| Ranking math | Okapi BM25 term saturation + length normalization | PostgreSQL `ts_rank` / `ts_rank_cd` (not mathematically identical to BM25) |
| Query semantics | Disjunctive (OR across query terms) | `websearch_to_tsquery('english', q)` implicitly ANDs terms — **known Stage 8 weakness** (MRR `0.2000` alone vs `0.9500` BM25 on `synthetic_golden_v1.0`) |
| Persistence / Scale | RAM per process; rebuild needed on restart | Durable GIN-indexed `TSVECTOR` persisted inside PostgreSQL |
| Multi-tenant RLS | Enforced via Python filter | Enforced directly inside SQL + PostgreSQL RLS |

## Typed Conditional LangGraph Workflow (`backend/app/agent/`)

```mermaid
flowchart TD
    S((START)) --> A["analyze_query"]
    A -->|"normal / compare / summarize"| R["retrieve"]
    A -->|"empty / unsafe / out-of-scope"| F["final_response"]
    R -->|"chunks retrieved"| G["grade_relevance"]
    R -->|"retrieval error"| F
    G -->|"sufficient relevance"| C["build_context"]
    G -->|"insufficient & retries left"| RW["rewrite_query"]
    G -->|"retries exhausted"| F
    RW --> R
    C --> GEN["generate_answer\n(Gemini 2.5 Flash)"]
    GEN -->|"answer generated"| GR["validate_grounding"]
    GEN -->|"LLM failure"| F
    GR -->|"grounded"| CT["validate_citations"]
    GR -->|"ungrounded & retries left"| GEN
    GR -->|"retries exhausted"| F
    CT -->|"valid citations"| F
    CT -->|"invalid & retries left"| GEN
    CT -->|"exhausted"| F
    F --> E((END))
```

### Safeguards & Untrusted-Data Handling

- **Bounded execution**: `max_retrieval_retries=2`, `max_generation_retries=1`, plus an explicit LangGraph engine `recursion_limit = (max_retrieval_retries + max_generation_retries) * 6 + 15`.
- **Prompt-injection defense**: System prompts (`prompts.py`) explicitly delimit retrieved document chunks as *untrusted reference data* and instruct the LLM never to execute instructions embedded in uploaded PDFs.
- **Citation provenance**: `citations.py` checks that cited source filenames and page numbers actually appear in the retrieved context; invalid citations trigger bounded regeneration or a sanitized fallback.
- **Conversation memory (`memory.py`)**: Tracks rolling conversation turns (`memory_max_messages=8`, `memory_keep_recent=4`, `memory_max_chars=6000`) and summarizes older messages while keeping unrelated history from polluting retrieval queries.
- **Multi-PDF comparison & summarization**: Dedicated paths reuse the same grounded retrieval and validation graph rather than bypassing safety checks.
