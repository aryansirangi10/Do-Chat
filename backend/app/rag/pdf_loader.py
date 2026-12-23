"""Unicode-safe PDF loader with page-accurate metadata, table extraction, and optional OCR."""

from __future__ import annotations

import io
import shutil
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from backend.app.core.config import RAGConfig
from backend.app.core.exceptions import PDFExtractionError
from backend.app.core.logging import get_logger
from backend.app.rag.cleaner import clean_text
from backend.app.rag.models import ExtractionResult, PageContent
from backend.app.rag.validation import safe_temp_pdf, sanitize_filename, validate_pdf_bytes

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class OCRCapabilities:
    """Detected availability of optional OCR Python packages and system binaries."""

    pytesseract_installed: bool
    pdf2image_installed: bool
    tesseract_binary: str | None
    pdftoppm_binary: str | None

    @property
    def is_available(self) -> bool:
        return (
            self.pytesseract_installed
            and self.pdf2image_installed
            and self.tesseract_binary is not None
            and self.pdftoppm_binary is not None
        )

    def missing_components(self) -> list[str]:
        missing: list[str] = []
        if not self.pytesseract_installed:
            missing.append("python package 'pytesseract'")
        if not self.pdf2image_installed:
            missing.append("python package 'pdf2image'")
        if self.tesseract_binary is None:
            missing.append("system binary 'tesseract'")
        if self.pdftoppm_binary is None:
            missing.append("system binary 'pdftoppm' (poppler)")
        return missing


def detect_ocr_capabilities() -> OCRCapabilities:
    """Probe OCR dependencies safely without raising."""
    try:
        import pytesseract  # noqa: F401

        has_pytesseract = True
    except ImportError:
        has_pytesseract = False

    try:
        import pdf2image  # noqa: F401

        has_pdf2image = True
    except ImportError:
        has_pdf2image = False

    return OCRCapabilities(
        pytesseract_installed=has_pytesseract,
        pdf2image_installed=has_pdf2image,
        tesseract_binary=shutil.which("tesseract"),
        pdftoppm_binary=shutil.which("pdftoppm"),
    )


def _format_table_as_markdown(rows: list[list[str | None]]) -> str:
    """Convert extracted table cells into a compact, readable Markdown table."""
    cleaned_rows: list[list[str]] = []
    max_cols = 0

    for row in rows:
        if not row:
            continue
        cells = [clean_text(str(cell)).replace("\n", " ").replace("|", "\\|") if cell is not None else "" for cell in row]
        if any(cells):
            cleaned_rows.append(cells)
            max_cols = max(max_cols, len(cells))

    if not cleaned_rows or max_cols == 0:
        return ""

    # Pad short rows so every row shares identical column count.
    padded = [row + [""] * (max_cols - len(row)) for row in cleaned_rows]
    header = padded[0]
    separator = ["---"] * max_cols
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _extract_tables_per_page(pdf_path: Path, total_pages: int) -> tuple[dict[int, list[str]], list[str]]:
    """Extract tables via pdfplumber keyed by 1-based page number, falling back gracefully."""
    warnings: list[str] = []
    tables_by_page: dict[int, list[str]] = {}

    try:
        import pdfplumber
    except ImportError:
        warnings.append("table_extraction_unavailable: pdfplumber is not installed")
        logger.warning("pdfplumber unavailable; skipping table extraction")
        return tables_by_page, warnings

    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page_idx in range(min(total_pages, len(pdf.pages))):
                page_number = page_idx + 1
                try:
                    raw_tables = pdf.pages[page_idx].extract_tables() or []
                    formatted = [
                        md
                        for raw_table in raw_tables
                        if (md := _format_table_as_markdown(raw_table))
                    ]
                    if formatted:
                        tables_by_page[page_number] = formatted
                except Exception as exc:
                    msg = f"table_extraction_failed_page_{page_number}"
                    warnings.append(msg)
                    logger.warning(
                        "Table extraction failed on page",
                        extra={"page_number": page_number, "error": str(exc)},
                    )
    except Exception as exc:
        warnings.append("table_extraction_failed_document")
        logger.warning("pdfplumber failed opening PDF", extra={"error": str(exc)})

    return tables_by_page, warnings


def _ocr_single_page(pdf_path: Path, page_number: int, *, language: str, dpi: int) -> str:
    """Run OCR on a single 1-based page using pdf2image + pytesseract."""
    import pytesseract
    from pdf2image import convert_from_path

    images = convert_from_path(
        str(pdf_path),
        dpi=dpi,
        first_page=page_number,
        last_page=page_number,
    )
    if not images:
        return ""
    raw_text = pytesseract.image_to_string(images[0], lang=language)
    return clean_text(raw_text)


class PDFLoader:
    """Validate and extract text, tables, and optional OCR content from untrusted PDFs."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self._config = config or RAGConfig()

    def load_file(
        self,
        file_path: str | Path,
        *,
        original_filename: str | None = None,
        doc_id: str | None = None,
    ) -> ExtractionResult:
        """Load a PDF from disk while preserving explicit *original_filename*."""
        path = Path(file_path)
        if not path.is_file():
            raise PDFExtractionError(
                f"PDF path not found: {path}",
                public_message="The requested PDF file could not be found.",
                code="PDF_NOT_FOUND",
            )
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise PDFExtractionError(
                f"Failed reading PDF '{path}': {exc}",
                public_message="Unable to read the PDF file.",
                code="PDF_READ_FAILED",
            ) from exc

        display_name = original_filename if original_filename is not None else path.name
        return self.load_bytes(data, original_filename=display_name, doc_id=doc_id)

    def load_bytes(
        self,
        data: bytes,
        *,
        original_filename: str,
        doc_id: str | None = None,
    ) -> ExtractionResult:
        """Validate and extract a PDF directly from untrusted raw bytes."""
        safe_name = sanitize_filename(original_filename)
        validated = validate_pdf_bytes(
            data,
            safe_name,
            max_size_bytes=self._config.max_pdf_size_bytes,
            max_pages=self._config.max_pdf_pages,
        )
        resolved_doc_id = doc_id or validated.sha256[:16]
        doc_warnings: list[str] = []
        ocr_used = False
        tables_extracted = 0

        # Probe OCR once if enabled so we emit at most one clear warning when unavailable.
        ocr_caps: OCRCapabilities | None = None
        ocr_warned = False
        if self._config.enable_ocr_fallback:
            ocr_caps = detect_ocr_capabilities()

        with safe_temp_pdf(data, validated.filename) as (tmp_path, _):
            tables_by_page: dict[int, list[str]] = {}
            if self._config.extract_tables:
                tables_by_page, table_warnings = _extract_tables_per_page(
                    tmp_path, validated.page_count
                )
                doc_warnings.extend(table_warnings)

            try:
                reader = PdfReader(io.BytesIO(data), strict=False)
            except Exception as exc:
                raise PDFExtractionError(
                    f"PyPDF failed reading validated PDF '{validated.filename}': {exc}",
                    public_message="Unable to extract text from the uploaded PDF.",
                ) from exc

            pages: list[PageContent] = []
            # Iterate every page with its true 1-based index so blank/failed pages never drift citations.
            for page_number, page in enumerate(reader.pages, start=1):
                page_warnings: list[str] = []
                page_text = ""
                method: str = "empty"

                try:
                    raw_text = page.extract_text() or ""
                    page_text = clean_text(raw_text)
                    method = "pypdf" if page_text else "empty"
                except Exception as exc:
                    page_warnings.append("text_extraction_failed")
                    method = "failed"
                    logger.warning(
                        "Page text extraction failed",
                        extra={
                            "file": validated.filename,
                            "page_number": page_number,
                            "error": str(exc),
                        },
                    )

                # Run optional OCR fallback only when extracted text is below configured minimum.
                if (
                    self._config.enable_ocr_fallback
                    and len(page_text) < self._config.min_chars_before_ocr
                ):
                    if ocr_caps is not None and ocr_caps.is_available:
                        try:
                            ocr_text = _ocr_single_page(
                                tmp_path,
                                page_number,
                                language=self._config.ocr_language,
                                dpi=self._config.ocr_dpi,
                            )
                            if len(ocr_text) > len(page_text):
                                page_text = ocr_text
                                method = "ocr"
                                ocr_used = True
                        except Exception as exc:
                            page_warnings.append("ocr_failed")
                            logger.warning(
                                "OCR failed on page",
                                extra={
                                    "file": validated.filename,
                                    "page_number": page_number,
                                    "error": str(exc),
                                },
                            )
                    else:
                        page_warnings.append("ocr_unavailable")
                        if not ocr_warned:
                            missing = ocr_caps.missing_components() if ocr_caps else ["ocr"]
                            doc_warnings.append(f"ocr_unavailable: missing {', '.join(missing)}")
                            logger.info(
                                "OCR fallback skipped due to missing dependencies",
                                extra={"file": validated.filename, "missing": missing},
                            )
                            ocr_warned = True

                page_tables = tables_by_page.get(page_number, [])
                tables_extracted += len(page_tables)

                pages.append(
                    PageContent(
                        page_number=page_number,
                        text=page_text,
                        tables=page_tables,
                        extraction_method=method,  # type: ignore[arg-type]
                        warnings=page_warnings,
                    )
                )

        result = ExtractionResult(
            doc_id=resolved_doc_id,
            source_filename=validated.filename,
            sha256=validated.sha256,
            size_bytes=validated.size_bytes,
            total_pages=validated.page_count,
            pages=pages,
            ocr_used=ocr_used,
            tables_extracted=tables_extracted,
            warnings=doc_warnings,
        )
        logger.info(
            "PDF extraction complete",
            extra={
                "doc_id": result.doc_id,
                "file": result.source_filename,
                "total_pages": result.total_pages,
                "non_empty_pages": sum(1 for p in result.pages if p.text or p.tables),
                "tables_extracted": result.tables_extracted,
                "ocr_used": result.ocr_used,
            },
        )
        return result
