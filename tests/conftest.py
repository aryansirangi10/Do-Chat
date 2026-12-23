"""Shared pytest fixtures: deterministic PDF builders and fake ML providers."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fpdf import FPDF
from pypdf import PdfWriter

from backend.app.rag.models import ChunkDocument, RetrievedChunk

# Locate a Unicode-capable system font on macOS/Linux when available.
_UNICODE_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def find_unicode_font() -> Path | None:
    for candidate in _UNICODE_FONT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return path
    return None


def make_pdf_bytes(pages: list[str], *, use_unicode_font: bool = False) -> bytes:
    """Create valid PDF bytes where empty string entries produce genuinely blank pages."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    font_family = "Helvetica"
    if use_unicode_font:
        font_path = find_unicode_font()
        if font_path is not None:
            pdf.add_font("UniTest", "", str(font_path))
            font_family = "UniTest"

    for text in pages:
        pdf.add_page()
        pdf.set_font(font_family, size=11)
        if text:
            pdf.multi_cell(0, 7, text)

    return bytes(pdf.output())


def make_table_pdf_bytes() -> bytes:
    """Create a single-page PDF containing a bordered 3x3 table."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    pdf.cell(0, 10, "Quarterly Financial Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    rows = [
        ["Quarter", "Revenue", "Growth"],
        ["Q1 2026", "120M", "12%"],
        ["Q2 2026", "145M", "21%"],
    ]
    col_widths = [50, 50, 50]
    for row in rows:
        for width, cell in zip(col_widths, row, strict=True):
            pdf.cell(width, 10, cell, border=1)
        pdf.ln()

    return bytes(pdf.output())


def make_encrypted_pdf_bytes(password: str = "secret123") -> bytes:
    """Create an encrypted PDF for negative validation tests."""
    import io

    from pypdf import PdfReader

    raw = make_pdf_bytes(["Confidential document content that should be rejected."])
    reader = PdfReader(io.BytesIO(raw))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt(password)

    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


class FakeEmbeddingProvider:
    """Deterministic keyword-hash embedding provider requiring zero model downloads."""

    def __init__(self, vocabulary: list[str] | None = None, model_name: str = "fake-embed-v1") -> None:
        self._vocab = vocabulary or [
            "security",
            "encryption",
            "oauth",
            "revenue",
            "quarterly",
            "margin",
            "latency",
            "retrieval",
            "bm25",
            "vector",
            "policy",
            "retention",
        ]
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        return self._model_name

    def _encode_one(self, text: str) -> list[float]:
        lower = text.lower()
        vec = [float(lower.count(term)) for term in self._vocab]
        # Small non-zero fallback projection avoids zero vectors for out-of-vocab text.
        if sum(vec) == 0.0:
            vec = [0.01 * ((idx + 1) % 3) for idx in range(len(self._vocab))]
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


class FakeReranker:
    """Deterministic reranker scoring candidates using explicit score overrides or overlap."""

    def __init__(
        self,
        score_map: dict[str, float] | None = None,
        model_name: str = "fake-cross-encoder-v1",
    ) -> None:
        self._score_map = score_map or {}
        self._model_name = model_name
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        self.calls.append((query, [c.chunk.chunk_id for c in candidates]))
        query_terms = set(query.lower().split())

        rescored: list[RetrievedChunk] = []
        for hit in candidates:
            cid = hit.chunk.chunk_id
            if cid in self._score_map:
                score = float(self._score_map[cid])
            else:
                doc_terms = set(hit.chunk.content.lower().split())
                score = float(len(query_terms & doc_terms))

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


@pytest.fixture
def sample_chunks() -> list[ChunkDocument]:
    return [
        ChunkDocument(
            chunk_id="doc1:p1:c0",
            doc_id="doc1",
            content="OAuth2 security architecture requires encryption in transit and strict token validation.",
            source_filename="security_policy.pdf",
            page_number=1,
            chunk_index=0,
            content_type="text",
            workspace_id="ws_alpha",
            metadata={"department": "security"},
        ),
        ChunkDocument(
            chunk_id="doc1:p2:c0",
            doc_id="doc1",
            content="Data retention policy specifies audit logs are kept for 365 days under ISO-27001.",
            source_filename="security_policy.pdf",
            page_number=2,
            chunk_index=0,
            content_type="text",
            workspace_id="ws_alpha",
            metadata={"department": "security"},
        ),
        ChunkDocument(
            chunk_id="doc2:p1:c0",
            doc_id="doc2",
            content="Quarterly revenue reached 145 million with operating margin expansion and strong growth.",
            source_filename="q2_report.pdf",
            page_number=1,
            chunk_index=0,
            content_type="text",
            workspace_id="ws_alpha",
            metadata={"department": "finance"},
        ),
        ChunkDocument(
            chunk_id="doc2:p3:t0",
            doc_id="doc2",
            content="| Quarter | Revenue | Margin |\n| --- | --- | --- |\n| Q2 2026 | 145M | 24% |",
            source_filename="q2_report.pdf",
            page_number=3,
            chunk_index=0,
            content_type="table",
            workspace_id="ws_alpha",
            metadata={"department": "finance"},
        ),
        ChunkDocument(
            chunk_id="doc3:p1:c0",
            doc_id="doc3",
            content="Private workspace security encryption roadmap and OAuth2 secrets rotation schedule.",
            source_filename="beta_secret.pdf",
            page_number=1,
            chunk_index=0,
            content_type="text",
            workspace_id="ws_beta",
            metadata={"department": "security"},
        ),
        ChunkDocument(
            chunk_id="doc4:p1:c0",
            doc_id="doc4",
            content="Hybrid retrieval combines dense vector search with BM25 lexical scoring to reduce latency.",
            source_filename="rag_design.pdf",
            page_number=1,
            chunk_index=0,
            content_type="text",
            workspace_id="ws_alpha",
            metadata={"department": "engineering"},
        ),
    ]
