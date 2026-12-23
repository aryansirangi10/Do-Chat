"""Shared evaluation runner helpers: config loading, corpus ingestion, deterministic embedder, writers."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from backend.app.core.config import RAGConfig
from backend.app.rag.bm25 import tokenize
from backend.app.rag.chunker import DocumentChunker
from backend.app.rag.embeddings import EmbeddingProvider, HuggingFaceEmbeddingsProvider
from backend.app.rag.models import ChunkDocument, RetrievedChunk
from backend.app.rag.pdf_loader import PDFLoader
from backend.app.rag.reranker import RerankerProtocol


class DeterministicHashEmbeddingProvider:
    """Offline, reproducible 384-dim signed hashing-trick dense embedder (zero downloads).

    Clearly labeled as a deterministic non-neural baseline so CI and offline runs are
    100% repeatable without claiming neural semantic-embedding accuracy.
    """

    def __init__(self, dimension: int = 384) -> None:
        self._dim = dimension

    @property
    def model_name(self) -> str:
        return f"deterministic_hash_{self._dim}"

    def _encode(self, text: str) -> list[float]:
        vec = [0.0] * self._dim
        tokens = tokenize(text)
        if not tokens:
            vec[0] = 1.0
            return vec
        # Add unigrams and bigrams weighted by sublinear TF.
        features = list(tokens) + [f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


class LexicalOverlapReranker:
    """Deterministic non-neural reranker scoring exact query-term coverage + bigram boost.

    Used strictly for offline CI benchmarking when neural CrossEncoder weights are absent.
    """

    @property
    def model_name(self) -> str:
        return "deterministic_lexical_reranker_v1"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        q_tokens = set(tokenize(query))
        q_list = tokenize(query)
        q_bigrams = {f"{q_list[i]} {q_list[i + 1]}" for i in range(len(q_list) - 1)}

        rescored: list[RetrievedChunk] = []
        for hit in candidates:
            d_tokens = set(tokenize(hit.chunk.content))
            lower = hit.chunk.content.lower()
            overlap = len(q_tokens & d_tokens) / float(len(q_tokens)) if q_tokens else 0.0
            bigram_bonus = 0.2 * sum(1 for bg in q_bigrams if bg in lower)
            score = overlap + bigram_bonus
            if score_threshold is not None and score < score_threshold:
                continue
            rescored.append(
                RetrievedChunk(
                    chunk=hit.chunk,
                    score=score,
                    retriever="hybrid+rerank",
                    rank=0,
                    dense_score=hit.dense_score,
                    bm25_score=hit.bm25_score,
                    rrf_score=hit.rrf_score,
                    rerank_score=score,
                )
            )
        rescored.sort(key=lambda item: item.score, reverse=True)
        if top_k is not None:
            rescored = rescored[:top_k]
        for rank, item in enumerate(rescored, start=1):
            item.rank = rank
        return rescored


def load_eval_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML config in {path}")
    return data


def seed_reproducibility(seed: int) -> None:
    random.seed(seed)


def get_environment_metadata() -> dict[str, Any]:
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "timestamp_utc": datetime.now(tz=UTC).isoformat(),
    }


def resolve_embedder(cfg: dict[str, Any]) -> EmbeddingProvider:
    ret_cfg = cfg.get("retrieval", {})
    mode = ret_cfg.get("embedder", "deterministic_tfidf_384")
    dim = int(ret_cfg.get("embedding_dimension", 384))
    if mode == "huggingface":
        return HuggingFaceEmbeddingsProvider(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu",
            normalize_embeddings=True,
        )
    return DeterministicHashEmbeddingProvider(dimension=dim)


def resolve_reranker() -> RerankerProtocol:
    return LexicalOverlapReranker()


def load_corpus_chunks(
    docs_dir: str | Path,
    *,
    workspace_id: str,
    rag_config: RAGConfig | None = None,
) -> tuple[list[ChunkDocument], dict[str, set[int]], dict[str, float]]:
    """Extract and chunk every PDF in *docs_dir*, returning chunks, page map, and timings."""
    import time

    directory = Path(docs_dir)
    pdf_files = sorted(directory.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in '{directory}'. Run build_sample_pdfs first.")

    cfg = rag_config or RAGConfig(enable_ocr_fallback=False, extract_tables=True, enable_reranking=False)
    loader = PDFLoader(cfg)
    chunker = DocumentChunker(cfg)

    all_chunks: list[ChunkDocument] = []
    corpus_pages: dict[str, set[int]] = {}
    extract_ms = 0.0
    chunk_ms = 0.0

    for pdf_path in pdf_files:
        t0 = time.perf_counter()
        extraction = loader.load_file(pdf_path, original_filename=pdf_path.name)
        extract_ms += (time.perf_counter() - t0) * 1000.0

        corpus_pages[extraction.source_filename] = {p.page_number for p in extraction.pages}

        t1 = time.perf_counter()
        chunks = chunker.chunk_extraction(extraction, workspace_id=workspace_id)
        chunk_ms += (time.perf_counter() - t1) * 1000.0
        all_chunks.extend(chunks)

    timings = {
        "pdf_count": float(len(pdf_files)),
        "chunk_count": float(len(all_chunks)),
        "extraction_ms": round(extract_ms, 3),
        "chunking_ms": round(chunk_ms, 3),
    }
    return all_chunks, corpus_pages, timings


def write_json_report(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_report(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
