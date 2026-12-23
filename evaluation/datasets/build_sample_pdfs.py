"""Deterministically generate synthetic evaluation PDFs (NOT real customer data)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from fpdf import FPDF

_FIXED_DATE = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)


def _write_pdf(output_path: Path, pages: list[tuple[str, list[list[str]] | None]]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_creation_date(_FIXED_DATE)  # keeps repeated generation deterministic

    for text, table_rows in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=11)
        if text:
            pdf.multi_cell(0, 7, text)
        if table_rows:
            pdf.ln(4)
            col_width = 55
            for row in table_rows:
                for cell in row:
                    pdf.cell(col_width, 9, cell, border=1)
                pdf.ln()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))


def build_all_sample_pdfs(output_dir: str | Path = "evaluation/datasets/sample_documents") -> list[Path]:
    """Generate 3 synthetic multi-page PDFs containing prose, tables, and unique identifiers."""
    out = Path(output_dir)

    security_pdf = out / "security_handbook.pdf"
    _write_pdf(
        security_pdf,
        [
            (
                "Enterprise Security Handbook (Synthetic Evaluation Fixture)\n\n"
                "Authentication Policy: All API clients must authenticate using short-lived JWT access tokens "
                "signed with HS256 and a 15 minute expiration window. Passwords are hashed using Argon2id with "
                "64 MiB memory cost, time cost 3, and parallelism 4. Legacy plaintext storage is strictly prohibited.",
                None,
            ),
            (
                "Refresh Token Rotation & Lockout\n\n"
                "Refresh tokens are 384-bit CSPRNG strings stored solely as SHA-256 hashes. Rotating a refresh "
                "token invalidates the previous token. Reusing a previously rotated token triggers immediate "
                "revocation of the entire token family. Repeated failed logins lock out the account and IP pair "
                "after 5 failed attempts for 300 seconds.",
                None,
            ),
            (
                "Audit Retention & Compliance Controls\n\n"
                "Security audit logs must be retained for 365 days under compliance standard ISO-27001. "
                "Workspace isolation is enforced at both the API authorization layer and PostgreSQL Row-Level "
                "Security using a non-superuser NOBYPASSRLS database role.",
                [
                    ["Role", "Upload Docs", "Delete Docs"],
                    ["Owner", "Yes", "Yes"],
                    ["Admin", "Yes", "Yes"],
                    ["Member", "Yes", "No"],
                    ["Viewer", "No", "No"],
                ],
            ),
        ],
    )

    finance_pdf = out / "q2_financials.pdf"
    _write_pdf(
        finance_pdf,
        [
            (
                "Q2 2026 Financial Summary (Synthetic Evaluation Fixture)\n\n"
                "Executive Highlights: Quarterly revenue reached 145 million USD in Q2 2026, representing "
                "21 percent year-over-year growth compared to Q2 2025. Operating margin expanded to 24 percent "
                "due to infrastructure cost optimization and lower inference latency expenses.",
                None,
            ),
            (
                "Regional Breakdown & Capital Allocation\n\n"
                "North America contributed 82 million USD while Europe contributed 43 million USD and APAC "
                "contributed 20 million USD. Research and development investment in retrieval quality and "
                "security auditing totaled 18 million USD during Q2 2026.",
                [
                    ["Quarter", "Revenue", "Margin"],
                    ["Q1 2026", "120M USD", "19%"],
                    ["Q2 2026", "145M USD", "24%"],
                ],
            ),
        ],
    )

    rag_pdf = out / "rag_architecture.pdf"
    _write_pdf(
        rag_pdf,
        [
            (
                "DocChat Retrieval Architecture (Synthetic Evaluation Fixture)\n\n"
                "Hybrid Retrieval Pipeline: DocChat combines dense vector cosine similarity search with lexical "
                "retrieval using Reciprocal Rank Fusion (RRF) with default constant k=60, dense weight 0.6, and "
                "lexical weight 0.4. Duplicate and near-duplicate chunks are removed using SHA-256 content hashes "
                "and a Jaccard similarity threshold of 0.85.",
                None,
            ),
            (
                "Verification & Agentic Safeguards\n\n"
                "The LangGraph workflow performs query analysis, relevance grading, bounded query rewriting "
                "(default max 2 retrieval retries), context budgeting with tiktoken (default 3000 tokens), "
                "grounding verification, and deterministic citation checking. Untrusted PDF chunks are wrapped "
                "in XML boundary tags and instructions inside documents are never obeyed.",
                None,
            ),
        ],
    )

    return [security_pdf, finance_pdf, rag_pdf]


if __name__ == "__main__":
    generated = build_all_sample_pdfs()
    for p in generated:
        print(f"Generated: {p}")
