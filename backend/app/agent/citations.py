"""Deterministic citation extraction and verification against retrieved chunk provenance."""

from __future__ import annotations

import re

from backend.app.agent.models import Citation, CitationValidationResult
from backend.app.rag.models import RetrievedChunk

# Matches inline citations formatted as [filename.pdf, p. 3] or [filename.pdf, page 3].
_CITATION_RE = re.compile(r"\[([^\[\],]+?)\s*,\s*(?:p\.?|page)\s*(\d+)\s*\]", re.IGNORECASE)

_REFUSAL_MARKERS = (
    "do not contain enough information",
    "don't contain enough information",
    "insufficient information",
    "no relevant information was found",
    "unable to answer based on the uploaded documents",
)


def is_refusal_answer(answer: str) -> bool:
    """Return True if *answer* explicitly declines to answer due to missing evidence."""
    lowered = answer.lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def extract_citations(answer: str) -> list[tuple[str, int, str]]:
    """Extract ``(source_filename, page_number, raw_match)`` tuples from *answer*."""
    results: list[tuple[str, int, str]] = []
    for match in _CITATION_RE.finditer(answer):
        filename = match.group(1).strip()
        page_num = int(match.group(2))
        results.append((filename, page_num, match.group(0)))
    return results


def strip_invalid_citations(answer: str, invalid_raw_tags: list[str]) -> str:
    """Remove unverified citation brackets cleanly without mangling surrounding prose."""
    cleaned = answer
    for tag in set(invalid_raw_tags):
        cleaned = cleaned.replace(tag, "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned.strip()


def validate_answer_citations(
    answer: str,
    included_chunks: list[RetrievedChunk],
    *,
    require_citations: bool = True,
) -> CitationValidationResult:
    """Deterministically verify every citation in *answer* exists in *included_chunks*."""
    if not answer or not answer.strip():
        return CitationValidationResult(
            is_valid=False,
            feedback="Answer text is empty.",
        )

    # Index valid provenance strictly from chunks actually supplied to the LLM.
    allowed_map: dict[tuple[str, int], RetrievedChunk] = {}
    for hit in included_chunks:
        key = (hit.chunk.source_filename.lower(), hit.chunk.page_number)
        allowed_map.setdefault(key, hit)

    raw_citations = extract_citations(answer)
    verified: list[Citation] = []
    seen_verified: set[tuple[str, int]] = set()
    invalid: list[str] = []

    for filename, page_num, raw_tag in raw_citations:
        key = (filename.lower(), page_num)
        matched_hit = allowed_map.get(key)
        if matched_hit is None:
            invalid.append(raw_tag)
            continue
        if key not in seen_verified:
            seen_verified.add(key)
            verified.append(
                Citation(
                    source_filename=matched_hit.chunk.source_filename,
                    page_number=matched_hit.chunk.page_number,
                    chunk_id=matched_hit.chunk.chunk_id,
                    content_type=matched_hit.chunk.content_type,
                )
            )

    if invalid:
        allowed_list = ", ".join(
            f"[{hit.chunk.source_filename}, p. {hit.chunk.page_number}]"
            for hit in included_chunks
        )
        return CitationValidationResult(
            is_valid=False,
            cited_sources=verified,
            invalid_citations=invalid,
            missing_citations=False,
            feedback=(
                f"Remove or fix fabricated/unverified citations: {', '.join(invalid)}. "
                f"Use ONLY these verified citations: {allowed_list}."
            ),
        )

    # Non-refusal answers must carry at least one verified citation when required.
    if require_citations and not verified and not is_refusal_answer(answer):
        allowed_list = ", ".join(
            f"[{hit.chunk.source_filename}, p. {hit.chunk.page_number}]"
            for hit in included_chunks
        )
        return CitationValidationResult(
            is_valid=False,
            cited_sources=[],
            invalid_citations=[],
            missing_citations=True,
            feedback=(
                "Every factual claim must include an inline citation formatted as "
                f"[source_filename, p. N]. Available verified sources: {allowed_list}."
            ),
        )

    return CitationValidationResult(
        is_valid=True,
        cited_sources=verified,
        invalid_citations=[],
        missing_citations=False,
        feedback="",
    )
