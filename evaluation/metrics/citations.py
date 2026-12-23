"""Citation accuracy, precision, recall, source/page checks, and context consistency metrics."""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.app.agent.citations import extract_citations
from backend.app.rag.models import RetrievedChunk


@dataclass(slots=True)
class CitationEvalScore:
    citation_precision: float
    citation_recall: float
    citation_correctness: float
    source_accuracy: float
    page_accuracy: float
    context_consistency: float
    invalid_citations: list[str] = field(default_factory=list)
    missing_citations: list[str] = field(default_factory=list)
    unsupported_citations: list[str] = field(default_factory=list)


def score_citations(
    *,
    answer: str,
    retrieved_chunks: list[RetrievedChunk],
    corpus_pages: dict[str, set[int]],
    expected_citations: list[str],
    unanswerable: bool = False,
) -> CitationEvalScore:
    """Evaluate inline ``[filename, p. N]`` citations against corpus, context, and ground truth."""
    raw_hits = extract_citations(answer)
    expected_set = {c.strip() for c in expected_citations}

    # Unanswerable items should emit zero citations.
    if unanswerable:
        invalid = [raw for _, _, raw in raw_hits]
        ok = 1.0 if not invalid else 0.0
        return CitationEvalScore(
            citation_precision=ok,
            citation_recall=1.0,
            citation_correctness=ok,
            source_accuracy=ok,
            page_accuracy=ok,
            context_consistency=ok,
            invalid_citations=invalid,
            missing_citations=[],
            unsupported_citations=invalid,
        )

    corpus_lower = {fname.lower(): (fname, pages) for fname, pages in corpus_pages.items()}
    context_keys = {
        f"{hit.chunk.source_filename}:p{hit.chunk.page_number}".lower()
        for hit in retrieved_chunks
    }

    cited_canonical: list[str] = []
    invalid_citations: list[str] = []
    unsupported_citations: list[str] = []
    valid_source_count = 0
    valid_page_count = 0
    in_context_count = 0

    for fname, page_num, raw_tag in raw_hits:
        entry = corpus_lower.get(fname.lower())
        if entry is None:
            invalid_citations.append(raw_tag)
            continue
        real_name, valid_pages = entry
        valid_source_count += 1
        if page_num not in valid_pages:
            invalid_citations.append(raw_tag)
            continue
        valid_page_count += 1
        canonical = f"{real_name}:p{page_num}"
        cited_canonical.append(canonical)
        if canonical.lower() in context_keys:
            in_context_count += 1
        else:
            unsupported_citations.append(raw_tag)

    cited_set = set(cited_canonical)
    total_raw = len(raw_hits)
    missing = sorted(expected_set - cited_set)

    if total_raw == 0:
        source_acc = 0.0 if expected_set else 1.0
        page_acc = 0.0 if expected_set else 1.0
        ctx_cons = 0.0 if expected_set else 1.0
        precision = 0.0 if expected_set else 1.0
    else:
        source_acc = valid_source_count / float(total_raw)
        page_acc = valid_page_count / float(total_raw)
        ctx_cons = in_context_count / float(total_raw)
        precision = len(cited_set & expected_set) / float(len(cited_set)) if cited_set else 0.0

    recall = len(cited_set & expected_set) / float(len(expected_set)) if expected_set else (1.0 if not cited_set else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return CitationEvalScore(
        citation_precision=round(precision, 4),
        citation_recall=round(recall, 4),
        citation_correctness=round(f1, 4),
        source_accuracy=round(source_acc, 4),
        page_accuracy=round(page_acc, 4),
        context_consistency=round(ctx_cons, 4),
        invalid_citations=invalid_citations,
        missing_citations=missing,
        unsupported_citations=unsupported_citations,
    )
