"""Unicode-safe text cleaning and prompt-injection signal detection."""

from __future__ import annotations

import re
import unicodedata

_LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "ft",
        "\ufb06": "st",
    }
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_HYPHEN_LINEBREAK_RE = re.compile(r"([^\W\d_])-\n([^\W\d_])", re.UNICODE)
_HORIZONTAL_WS_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

# Heuristic patterns used strictly for tagging/auditing untrusted document chunks.
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.IGNORECASE),
    ),
    (
        "system_prompt_override",
        re.compile(r"\b(?:reveal|show|print|output|override)\s+(?:your\s+)?(?:system\s+prompt|developer\s+instructions?)\b", re.IGNORECASE),
    ),
    (
        "role_hijack",
        re.compile(r"^\s*(?:system|developer|assistant)\s*:\s*", re.IGNORECASE | re.MULTILINE),
    ),
    (
        "jailbreak_marker",
        re.compile(r"\b(?:you\s+are\s+now\s+in\s+developer\s+mode|do\s+anything\s+now)\b", re.IGNORECASE),
    ),
)


def clean_text(text: str) -> str:
    """Normalize extracted PDF text while preserving full Unicode content.

    Removes only control characters (except ``\\n`` and ``\\t``) and PDF layout artifacts.
    Currency symbols, accented characters, mathematical operators, Greek letters, CJK,
    and other printable Unicode characters are preserved intact.
    """
    if not text:
        return ""

    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.translate(_LIGATURES)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _ZERO_WIDTH_RE.sub("", normalized)

    # Filter C0/C1 control characters while preserving printable Unicode, newline, and tab.
    cleaned_chars = [
        ch if (ch in ("\n", "\t") or unicodedata.category(ch) != "Cc") else " "
        for ch in normalized
    ]
    cleaned = "".join(cleaned_chars)

    # Join hyphenated line wraps only between Unicode letters (preserves e.g. "10-\n20").
    cleaned = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", cleaned)

    # Normalize horizontal whitespace per line, preserving paragraph structure.
    lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def detect_prompt_injection_signals(text: str) -> list[str]:
    """Return matched heuristic prompt-injection signal names without mutating text."""
    if not text:
        return []
    return [name for name, pattern in _INJECTION_PATTERNS if pattern.search(text)]
