"""Pydantic dataset schemas, SHA-256 checksums, and validated JSONL loaders."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

EvaluationCategory = Literal[
    "direct_factual",
    "multi_page",
    "multi_chunk",
    "table",
    "multi_pdf",
    "ambiguous",
    "unanswerable",
    "citation_verification",
]


class RetrievalGroundTruthItem(BaseModel):
    query_id: str = Field(min_length=1)
    question: str = Field(min_length=3)
    category: EvaluationCategory
    relevant_documents: list[str] = Field(default_factory=list)
    relevant_pages: dict[str, list[int]] = Field(
        default_factory=dict,
        description="Mapping of source_filename -> sorted list of relevant 1-based page numbers.",
    )
    graded_relevance: dict[str, int] = Field(
        default_factory=dict,
        description="Mapping of 'filename:pN' -> graded relevance score (0, 1, or 2) for NDCG@K.",
    )
    origin: str = Field(default="synthetic_authored_for_evaluation")
    notes: str = ""


class GoldenQAItem(BaseModel):
    qa_id: str = Field(min_length=1)
    question: str = Field(min_length=3)
    category: EvaluationCategory
    relevant_documents: list[str] = Field(default_factory=list)
    relevant_pages: dict[str, list[int]] = Field(default_factory=dict)
    expected_answer: str = ""
    expected_key_facts: list[str] = Field(default_factory=list)
    expected_citations: list[str] = Field(
        default_factory=list,
        description="Expected canonical citations e.g. 'security_handbook.pdf:p1'.",
    )
    unanswerable: bool = False
    origin: str = Field(default="synthetic_authored_for_evaluation")
    notes: str = ""


def compute_dataset_checksum(paths: list[Path]) -> str:
    """Compute a stable SHA-256 checksum across all dataset files."""
    hasher = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.name):
        hasher.update(path.name.encode("utf-8"))
        hasher.update(path.read_bytes())
    return hasher.hexdigest()


def load_retrieval_ground_truth(path: str | Path) -> list[RetrievalGroundTruthItem]:
    file_path = Path(path)
    items: list[RetrievalGroundTruthItem] = []
    seen_ids: set[str] = set()
    for line_no, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        payload = json.loads(line)
        item = RetrievalGroundTruthItem.model_validate(payload)
        if item.query_id in seen_ids:
            raise ValueError(f"Duplicate query_id '{item.query_id}' at line {line_no}")
        seen_ids.add(item.query_id)
        for grade in item.graded_relevance.values():
            if grade not in (0, 1, 2):
                raise ValueError(f"Invalid graded relevance {grade} for '{item.query_id}'; must be 0, 1, or 2.")
        items.append(item)
    if not items:
        raise ValueError(f"Retrieval ground truth file '{file_path}' is empty.")
    return items


def load_golden_qa(path: str | Path) -> list[GoldenQAItem]:
    file_path = Path(path)
    items: list[GoldenQAItem] = []
    seen_ids: set[str] = set()
    for line_no, raw in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        payload = json.loads(line)
        item = GoldenQAItem.model_validate(payload)
        if item.qa_id in seen_ids:
            raise ValueError(f"Duplicate qa_id '{item.qa_id}' at line {line_no}")
        seen_ids.add(item.qa_id)
        if item.unanswerable and item.expected_citations:
            raise ValueError(f"Unanswerable item '{item.qa_id}' must not declare expected_citations.")
        items.append(item)
    if not items:
        raise ValueError(f"Golden QA file '{file_path}' is empty.")
    return items
