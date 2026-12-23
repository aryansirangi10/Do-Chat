"""Token-aware context builder with provenance headers and untrusted-content delimiters."""

from __future__ import annotations

import html
import re

from backend.app.core.config import RAGConfig
from backend.app.core.logging import get_logger
from backend.app.rag.models import BuiltContext, RetrievedChunk

logger = get_logger(__name__)

_DELIMITER_TAG_RE = re.compile(r"</?\s*document_chunk\b[^>]*>", re.IGNORECASE)


def _neutralize_delimiter_breakout(text: str) -> str:
    """Prevent untrusted document text from closing or forging context wrapper tags."""
    return _DELIMITER_TAG_RE.sub(lambda match: html.escape(match.group(0)), text)


class TokenCounter:
    """Counts tokens using tiktoken with an offline fallback estimator."""

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self._encoding_name = encoding_name
        self._encoding = None
        self._fallback_warned = False

    def _get_encoding(self):
        if self._encoding is None and not self._fallback_warned:
            try:
                import tiktoken

                self._encoding = tiktoken.get_encoding(self._encoding_name)
            except Exception as exc:
                self._fallback_warned = True
                logger.warning(
                    "tiktoken encoding unavailable; falling back to heuristic token count",
                    extra={"encoding": self._encoding_name, "error": str(exc)},
                )
        return self._encoding

    def count(self, text: str) -> int:
        if not text:
            return 0
        enc = self._get_encoding()
        if enc is not None:
            return len(enc.encode(text))
        # Conservative fallback (~4 chars/token) when offline without cached BPE file.
        return max(1, (len(text) + 3) // 4)

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text:
            return ""
        enc = self._get_encoding()
        if enc is not None:
            tokens = enc.encode(text)
            if len(tokens) <= max_tokens:
                return text
            return enc.decode(tokens[:max_tokens])
        approx_chars = max_tokens * 4
        return text[:approx_chars]


class ContextBuilder:
    """Constructs a token-bounded, injection-delimited LLM context string."""

    def __init__(self, config: RAGConfig | None = None, *, token_counter: TokenCounter | None = None) -> None:
        self._config = config or RAGConfig()
        self._counter = token_counter or TokenCounter(self._config.tokenizer_encoding)

    def build(
        self,
        hits: list[RetrievedChunk],
        *,
        max_tokens: int | None = None,
    ) -> BuiltContext:
        budget = max_tokens if max_tokens is not None else self._config.max_context_tokens
        if not hits or budget <= 0:
            return BuiltContext(
                formatted_context="",
                included_chunks=[],
                dropped_chunks=list(hits),
                total_tokens=0,
                max_tokens=budget,
                truncated=bool(hits),
            )

        separator = "\n\n"
        sep_tokens = self._counter.count(separator)
        blocks: list[str] = []
        included: list[RetrievedChunk] = []
        dropped: list[RetrievedChunk] = []
        used_tokens = 0
        truncated = False

        for hit in hits:
            chunk = hit.chunk
            open_tag = (
                f'<document_chunk id="{html.escape(chunk.chunk_id, quote=True)}" '
                f'source="{html.escape(chunk.source_filename, quote=True)}" '
                f'page="{chunk.page_number}" '
                f'type="{html.escape(chunk.content_type, quote=True)}" '
                f'trust="untrusted">'
            )
            close_tag = "</document_chunk>"
            body = _neutralize_delimiter_breakout(chunk.content.strip())
            block = f"{open_tag}\n{body}\n{close_tag}"

            prefix_tokens = sep_tokens if blocks else 0
            block_tokens = self._counter.count(block)

            if used_tokens + prefix_tokens + block_tokens <= budget:
                blocks.append(block)
                included.append(hit)
                used_tokens += prefix_tokens + block_tokens
                continue

            # If no chunk has fit yet or meaningful room remains, truncate this chunk safely.
            wrapper_tokens = self._counter.count(f"{open_tag}\n\n{close_tag}")
            remaining = budget - used_tokens - prefix_tokens - wrapper_tokens
            if remaining >= self._config.reserve_chunk_overhead_tokens and not included:
                clipped_body = self._counter.truncate_to_tokens(body, remaining).strip()
                if clipped_body:
                    clipped_block = f"{open_tag}\n{clipped_body}\n{close_tag}"
                    clipped_tokens = self._counter.count(clipped_block)
                    if used_tokens + prefix_tokens + clipped_tokens <= budget:
                        blocks.append(clipped_block)
                        included.append(hit)
                        used_tokens += prefix_tokens + clipped_tokens
                        truncated = True
                        continue

            dropped.append(hit)
            truncated = True

        formatted = separator.join(blocks)
        actual_tokens = self._counter.count(formatted) if formatted else 0

        logger.info(
            "Context built",
            extra={
                "included": len(included),
                "dropped": len(dropped),
                "total_tokens": actual_tokens,
                "max_tokens": budget,
                "truncated": truncated,
            },
        )
        return BuiltContext(
            formatted_context=formatted,
            included_chunks=included,
            dropped_chunks=dropped,
            total_tokens=actual_tokens,
            max_tokens=budget,
            truncated=truncated,
        )
