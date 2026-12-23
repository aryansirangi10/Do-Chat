"""XSS-safe text helpers, formatters, and pre-upload PDF validation."""

from __future__ import annotations

import html
import re
from datetime import datetime

_PDF_MAGIC = b"%PDF-"
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def safe_plain_text(value: object, *, max_len: int | None = None) -> str:
    """Convert untrusted text to sanitized plain text safe for Streamlit native widgets."""
    text = "" if value is None else str(value)
    text = _CONTROL_CHARS_RE.sub(" ", text).strip()
    if max_len is not None and len(text) > max_len:
        return text[: max_len - 3].rstrip() + "..."
    return text


def escape_html_text(value: object) -> str:
    """Escape HTML special characters for strict defense-in-depth."""
    return html.escape(safe_plain_text(value), quote=True)


def sanitize_display_filename(filename: str) -> str:
    """Strip directory components and control characters for safe UI display."""
    base = filename.replace("\\", "/").rsplit("/", 1)[-1]
    return safe_plain_text(base, max_len=120) or "document.pdf"


def format_bytes(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def format_timestamp(value: str | datetime | None) -> str:
    if not value:
        return "—"
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return safe_plain_text(value, max_len=24)
    else:
        dt = value
    return dt.strftime("%Y-%m-%d %H:%M UTC")


def validate_upload_file(
    data: bytes,
    filename: str,
    *,
    max_upload_mb: int = 25,
) -> str | None:
    """Pre-upload client-side validation returning a safe error message or None if valid.

    NOTE: This improves UX only; FastAPI enforces authoritative validation server-side.
    """
    clean_name = sanitize_display_filename(filename)
    if not clean_name.lower().endswith(".pdf"):
        return "Only PDF files (.pdf) are supported."
    if not data:
        return "The selected file is empty."
    max_bytes = max_upload_mb * 1024 * 1024
    if len(data) > max_bytes:
        return f"File exceeds the {max_upload_mb} MB upload limit."
    if _PDF_MAGIC not in data[:1024]:
        return "The selected file does not contain a valid PDF header."
    return None
