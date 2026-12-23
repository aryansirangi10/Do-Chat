"""Retrieval quality metrics: Precision@K, Recall@K, MRR, NDCG@K, and Hit Rate@K.

Canonical relevance units use ``"{source_filename}:p{page_number}"`` so multiple chunks
from the same page cannot artificially inflate Recall@K or NDCG@K above 1.0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from backend.app.rag.models import RetrievedChunk


def canonical_page_key(source_filename: str, page_number: int) -> str:
    return f"{source_filename}:p{page_number}"


def deduplicate_ranked_keys(hits: list[RetrievedChunk]) -> list[str]:
    """Return unique canonical ``filename:pN`` keys preserving first-seen rank order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for hit in hits:
        key = canonical_page_key(hit.chunk.source_filename, hit.chunk.page_number)
        if key not in seen:
            seen.add(key)
            ordered.append(key)
    return ordered


def precision_at_k(retrieved_keys: list[str], relevant_keys: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    window = retrieved_keys[:k]
    if not window:
        return 0.0
    hits = sum(1 for key in window if key in relevant_keys)
    return hits / float(k)


def recall_at_k(retrieved_keys: list[str], relevant_keys: set[str], k: int) -> float:
    if not relevant_keys or k <= 0:
        return 0.0
    window = set(retrieved_keys[:k])
    hits = len(window & relevant_keys)
    return hits / float(len(relevant_keys))


def reciprocal_rank(retrieved_keys: list[str], relevant_keys: set[str]) -> float:
    for rank, key in enumerate(retrieved_keys, start=1):
        if key in relevant_keys:
            return 1.0 / float(rank)
    return 0.0


def hit_rate_at_k(retrieved_keys: list[str], relevant_keys: set[str], k: int) -> float:
    if not relevant_keys or k <= 0:
        return 0.0
    return 1.0 if any(key in relevant_keys for key in retrieved_keys[:k]) else 0.0


def ndcg_at_k(retrieved_keys: list[str], graded_relevance: dict[str, int], k: int) -> float:
    if k <= 0 or not graded_relevance:
        return 0.0

    def _dcg(gains: list[int]) -> float:
        return sum((2**rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(gains))

    actual_gains = [graded_relevance.get(key, 0) for key in retrieved_keys[:k]]
    ideal_gains = sorted(graded_relevance.values(), reverse=True)[:k]
    idcg = _dcg(ideal_gains)
    if idcg == 0.0:
        return 0.0
    return _dcg(actual_gains) / idcg


@dataclass(slots=True)
class QueryRetrievalScore:
    query_id: str
    category: str
    retrieved_keys: list[str]
    relevant_keys: list[str]
    precision_at_k: dict[int, float] = field(default_factory=dict)
    recall_at_k: dict[int, float] = field(default_factory=dict)
    hit_rate_at_k: dict[int, float] = field(default_factory=dict)
    ndcg_at_k: dict[int, float] = field(default_factory=dict)
    mrr: float = 0.0
    latency_ms: float = 0.0


def score_retrieval_query(
    *,
    query_id: str,
    category: str,
    hits: list[RetrievedChunk],
    graded_relevance: dict[str, int],
    k_values: list[int],
    latency_ms: float = 0.0,
) -> QueryRetrievalScore:
    """Compute per-query retrieval metrics using deduplicated page-level canonical keys."""
    retrieved_keys = deduplicate_ranked_keys(hits)
    relevant_keys = {key for key, grade in graded_relevance.items() if grade > 0}

    return QueryRetrievalScore(
        query_id=query_id,
        category=category,
        retrieved_keys=retrieved_keys,
        relevant_keys=sorted(relevant_keys),
        precision_at_k={k: round(precision_at_k(retrieved_keys, relevant_keys, k), 4) for k in k_values},
        recall_at_k={k: round(recall_at_k(retrieved_keys, relevant_keys, k), 4) for k in k_values},
        hit_rate_at_k={k: round(hit_rate_at_k(retrieved_keys, relevant_keys, k), 4) for k in k_values},
        ndcg_at_k={k: round(ndcg_at_k(retrieved_keys, graded_relevance, k), 4) for k in k_values},
        mrr=round(reciprocal_rank(retrieved_keys, relevant_keys), 4),
        latency_ms=round(latency_ms, 3),
    )


def aggregate_retrieval_scores(
    scores: list[QueryRetrievalScore],
    *,
    k_values: list[int],
) -> dict[str, float]:
    """Mean aggregate metrics across all evaluated queries."""
    if not scores:
        return {}
    n = float(len(scores))
    summary: dict[str, float] = {
        "mrr": round(sum(s.mrr for s in scores) / n, 4),
    }
    for k in k_values:
        summary[f"precision@{k}"] = round(sum(s.precision_at_k[k] for s in scores) / n, 4)
        summary[f"recall@{k}"] = round(sum(s.recall_at_k[k] for s in scores) / n, 4)
        summary[f"hit_rate@{k}"] = round(sum(s.hit_rate_at_k[k] for s in scores) / n, 4)
        summary[f"ndcg@{k}"] = round(sum(s.ndcg_at_k[k] for s in scores) / n, 4)
    return summary
