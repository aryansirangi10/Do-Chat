"""PDF validation and safe temporary file handling."""

from __future__ import annotations

import hashlib
import io
import os
import re
import tempfile
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from backend.app.core.exceptions import PDFValidationError
from backend.app.core.logging import get_logger

logger = get_logger(__name__)

_PDF_MAGIC = b"%PDF-"
_MAX_FILENAME_LENGTH = 180
_CONTROL_AND_PATH_CHARS = re.compile(r'[\x00-\x1f\x7f<>:"/\\|?*]+')


@dataclass(frozen=True, slots=True)
class ValidatedPDF:
    """Summary returned after validating an untrusted PDF payload."""

    filename: str
    sha256: str
    size_bytes: int
    page_count: int


def sanitize_filename(raw_name: str) -> str:
    """Sanitize an untrusted filename while preserving readable Unicode characters."""
    if not raw_name or not raw_name.strip():
        return "document.pdf"

    # Normalize Unicode and drop any directory components across POSIX and Windows.
    normalized = unicodedata.normalize("NFC", raw_name)
    basename = normalized.replace("\\", "/").rsplit("/", 1)[-1]
    basename = _CONTROL_AND_PATH_CHARS.sub("_", basename).strip(" .")

    if not basename:
        return "document.pdf"

    stem, ext = os.path.splitext(basename)
    stem = stem.strip(" .") or "document"
    if ext.lower() != ".pdf":
        stem = f"{stem}{ext}".strip(" .") or "document"
        ext = ".pdf"

    max_stem_len = _MAX_FILENAME_LENGTH - len(ext)
    if len(stem) > max_stem_len:
        stem = stem[:max_stem_len].rstrip(" .") or "document"

    return f"{stem}{ext.lower()}"


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def validate_pdf_bytes(
    data: bytes,
    filename: str,
    *,
    max_size_bytes: int,
    max_pages: int,
) -> ValidatedPDF:
    """Validate untrusted PDF bytes for magic header, size, encryption, and page count."""
    safe_name = sanitize_filename(filename)

    if not data:
        raise PDFValidationError(
            f"Empty upload received for '{safe_name}'.",
            public_message="The uploaded PDF file is empty.",
            code="PDF_EMPTY",
        )

    size_bytes = len(data)
    if size_bytes > max_size_bytes:
        limit_mb = max_size_bytes / (1024 * 1024)
        raise PDFValidationError(
            f"PDF '{safe_name}' size {size_bytes} exceeds limit {max_size_bytes}.",
            public_message=f"The uploaded PDF exceeds the maximum allowed size of {limit_mb:.1f} MB.",
            code="PDF_TOO_LARGE",
        )

    # PDF specification allows optional leading bytes before %PDF- within first 1024 bytes.
    if _PDF_MAGIC not in data[:1024]:
        raise PDFValidationError(
            f"File '{safe_name}' missing %PDF- magic header.",
            public_message="The uploaded file does not appear to be a valid PDF document.",
            code="PDF_INVALID_HEADER",
        )

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
    except (PdfReadError, ValueError, OSError, TypeError) as exc:
        logger.warning("PDF structural validation failed", extra={"file": safe_name, "error": str(exc)})
        raise PDFValidationError(
            f"Corrupted PDF structure in '{safe_name}': {exc}",
            public_message="The uploaded PDF is corrupted or cannot be parsed.",
            code="PDF_CORRUPTED",
        ) from exc

    if reader.is_encrypted:
        raise PDFValidationError(
            f"Encrypted PDF rejected: '{safe_name}'.",
            public_message="Password-protected or encrypted PDFs are not supported.",
            code="PDF_ENCRYPTED",
        )

    try:
        page_count = len(reader.pages)
    except Exception as exc:
        logger.warning("PDF page enumeration failed", extra={"file": safe_name, "error": str(exc)})
        raise PDFValidationError(
            f"Failed reading pages of '{safe_name}': {exc}",
            public_message="The uploaded PDF has an unreadable page structure.",
            code="PDF_UNREADABLE_PAGES",
        ) from exc

    if page_count == 0:
        raise PDFValidationError(
            f"PDF '{safe_name}' contains 0 pages.",
            public_message="The uploaded PDF contains no pages.",
            code="PDF_NO_PAGES",
        )

    if page_count > max_pages:
        raise PDFValidationError(
            f"PDF '{safe_name}' page count {page_count} exceeds limit {max_pages}.",
            public_message=f"The uploaded PDF exceeds the maximum allowed limit of {max_pages} pages.",
            code="PDF_TOO_MANY_PAGES",
        )

    digest = compute_sha256(data)
    logger.info(
        "PDF validated",
        extra={
            "file": safe_name,
            "size_bytes": size_bytes,
            "page_count": page_count,
            "sha256_prefix": digest[:12],
        },
    )
    return ValidatedPDF(
        filename=safe_name,
        sha256=digest,
        size_bytes=size_bytes,
        page_count=page_count,
    )


@contextmanager
def safe_temp_pdf(data: bytes, filename: str) -> Iterator[tuple[Path, str]]:
    """Write validated PDF bytes to an owner-only temporary file and always clean up."""
    safe_name = sanitize_filename(filename)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix="dochat_",
            suffix=".pdf",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            with suppress(OSError):
                os.chmod(tmp_path, 0o600)
            handle.write(data)
        yield tmp_path, safe_name
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Failed deleting temporary PDF", extra={"path": str(tmp_path), "error": str(exc)})
