"""Unit tests for PDF validation, Unicode extraction, page accuracy, tables, and OCR fallback."""

from __future__ import annotations

import pytest

from backend.app.core.config import RAGConfig
from backend.app.core.exceptions import PDFValidationError
from backend.app.rag.pdf_loader import OCRCapabilities, PDFLoader
from backend.app.rag.validation import sanitize_filename, validate_pdf_bytes
from tests.conftest import (
    find_unicode_font,
    make_encrypted_pdf_bytes,
    make_pdf_bytes,
    make_table_pdf_bytes,
)


def test_invalid_pdf_empty_bytes() -> None:
    with pytest.raises(PDFValidationError) as exc_info:
        validate_pdf_bytes(b"", "empty.pdf", max_size_bytes=1024, max_pages=10)
    assert exc_info.value.code == "PDF_EMPTY"
    assert "traceback" not in exc_info.value.to_safe_dict()["message"].lower()


def test_invalid_pdf_missing_magic_header() -> None:
    with pytest.raises(PDFValidationError) as exc_info:
        validate_pdf_bytes(b"<html>not a pdf</html>", "fake.pdf", max_size_bytes=1024, max_pages=10)
    assert exc_info.value.code == "PDF_INVALID_HEADER"


def test_invalid_pdf_corrupted_structure() -> None:
    with pytest.raises(PDFValidationError) as exc_info:
        validate_pdf_bytes(b"%PDF-1.7\ngarbage-corrupted-body", "bad.pdf", max_size_bytes=1024, max_pages=10)
    assert exc_info.value.code == "PDF_CORRUPTED"


def test_invalid_pdf_exceeds_size_limit() -> None:
    pdf_bytes = make_pdf_bytes(["Valid page content for size check."])
    with pytest.raises(PDFValidationError) as exc_info:
        validate_pdf_bytes(pdf_bytes, "large.pdf", max_size_bytes=50, max_pages=10)
    assert exc_info.value.code == "PDF_TOO_LARGE"


def test_invalid_pdf_exceeds_page_limit() -> None:
    pdf_bytes = make_pdf_bytes(["Page one.", "Page two.", "Page three."])
    with pytest.raises(PDFValidationError) as exc_info:
        validate_pdf_bytes(pdf_bytes, "many.pdf", max_size_bytes=5_000_000, max_pages=2)
    assert exc_info.value.code == "PDF_TOO_MANY_PAGES"


def test_invalid_pdf_encrypted_rejected() -> None:
    encrypted = make_encrypted_pdf_bytes("topsecret")
    with pytest.raises(PDFValidationError) as exc_info:
        validate_pdf_bytes(encrypted, "secret.pdf", max_size_bytes=5_000_000, max_pages=10)
    assert exc_info.value.code == "PDF_ENCRYPTED"


def test_sanitize_filename_blocks_path_traversal_and_keeps_unicode() -> None:
    assert sanitize_filename("../../etc/passwd") == "passwd.pdf"
    assert sanitize_filename(r"C:\Users\bob\Q2_Report.PDF") == "Q2_Report.pdf"
    assert sanitize_filename("Rapport_café_2026.pdf") == "Rapport_café_2026.pdf"
    assert sanitize_filename("   ") == "document.pdf"


def test_blank_pages_preserve_true_page_numbers() -> None:
    # Page 1 has text, page 2 is blank, page 3 has text, page 4 is blank, page 5 has text.
    pdf_bytes = make_pdf_bytes(
        [
            "Introduction on actual page one with enough content to read clearly.",
            "",
            "Methodology appears on actual page three after a blank page.",
            "",
            "Conclusion appears on actual page five after another blank page.",
        ]
    )
    config = RAGConfig(enable_ocr_fallback=False, extract_tables=False)
    result = PDFLoader(config).load_bytes(pdf_bytes, original_filename="study_report.pdf")

    assert result.total_pages == 5
    assert [page.page_number for page in result.pages] == [1, 2, 3, 4, 5]
    assert result.pages[0].extraction_method == "pypdf"
    assert "actual page one" in result.pages[0].text
    assert result.pages[1].extraction_method == "empty"
    assert result.pages[1].text == ""
    assert "actual page three" in result.pages[2].text
    assert result.pages[3].extraction_method == "empty"
    assert "actual page five" in result.pages[4].text


def test_original_filename_preserved_even_from_temp_path(tmp_path) -> None:
    pdf_bytes = make_pdf_bytes(["Quarterly earnings overview and guidance summary for investors."])
    temp_file = tmp_path / "tmp_random_987654.pdf"
    temp_file.write_bytes(pdf_bytes)

    config = RAGConfig(enable_ocr_fallback=False, extract_tables=False)
    result = PDFLoader(config).load_file(temp_file, original_filename="FY2026_Earnings_Report.pdf")

    assert result.source_filename == "FY2026_Earnings_Report.pdf"
    assert "tmp_random_987654" not in result.source_filename


@pytest.mark.skipif(find_unicode_font() is None, reason="No Unicode TTF font available on host")
def test_unicode_content_preserved_through_pdf_extraction() -> None:
    sample = "Revenue €125M ± 5%, margin ≥ 18%, café naïve résumé, §4.2, Tokyo 東京"
    pdf_bytes = make_pdf_bytes([sample], use_unicode_font=True)

    config = RAGConfig(enable_ocr_fallback=False, extract_tables=False)
    result = PDFLoader(config).load_bytes(pdf_bytes, original_filename="global_report.pdf")

    extracted = result.pages[0].text
    for token in ("€125M", "±", "≥", "café", "naïve", "résumé", "§4.2"):
        assert token in extracted


def test_table_extraction_captures_markdown_table() -> None:
    pdf_bytes = make_table_pdf_bytes()
    config = RAGConfig(enable_ocr_fallback=False, extract_tables=True)
    result = PDFLoader(config).load_bytes(pdf_bytes, original_filename="financial_table.pdf")

    assert result.tables_extracted >= 1
    table_md = result.pages[0].tables[0]
    assert "| Quarter | Revenue | Growth |" in table_md
    assert "145M" in table_md


def test_ocr_fallback_gracefully_skips_when_binaries_missing(monkeypatch) -> None:
    pdf_bytes = make_pdf_bytes([""])  # Empty/scanned-like page triggers OCR check
    monkeypatch.setattr(
        "backend.app.rag.pdf_loader.detect_ocr_capabilities",
        lambda: OCRCapabilities(
            pytesseract_installed=True,
            pdf2image_installed=True,
            tesseract_binary=None,
            pdftoppm_binary=None,
        ),
    )

    config = RAGConfig(enable_ocr_fallback=True, extract_tables=False, min_chars_before_ocr=20)
    result = PDFLoader(config).load_bytes(pdf_bytes, original_filename="scanned.pdf")

    assert result.ocr_used is False
    assert "ocr_unavailable" in result.pages[0].warnings
    assert any("tesseract" in warning for warning in result.warnings)


def test_ocr_fallback_invoked_when_available(monkeypatch) -> None:
    pdf_bytes = make_pdf_bytes([""])
    monkeypatch.setattr(
        "backend.app.rag.pdf_loader.detect_ocr_capabilities",
        lambda: OCRCapabilities(
            pytesseract_installed=True,
            pdf2image_installed=True,
            tesseract_binary="/usr/bin/tesseract",
            pdftoppm_binary="/usr/bin/pdftoppm",
        ),
    )
    monkeypatch.setattr(
        "backend.app.rag.pdf_loader._ocr_single_page",
        lambda path, page_number, language, dpi: "Recovered scanned text on page one.",
    )

    config = RAGConfig(enable_ocr_fallback=True, extract_tables=False, min_chars_before_ocr=20)
    result = PDFLoader(config).load_bytes(pdf_bytes, original_filename="scanned_ok.pdf")

    assert result.ocr_used is True
    assert result.pages[0].extraction_method == "ocr"
    assert "Recovered scanned text" in result.pages[0].text
