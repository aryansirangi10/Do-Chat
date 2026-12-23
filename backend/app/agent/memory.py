"""Bounded conversational memory with automatic summarization of older turns."""

from __future__ import annotations

from backend.app.agent.llm import LLMProvider
from backend.app.agent.models import ChatMessage, ConversationState
from backend.app.agent.prompts import SUMMARIZE_MEMORY_SYSTEM
from backend.app.core.config import AgentConfig
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


def _total_chars(state: ConversationState) -> int:
    return len(state.summary) + sum(len(msg.content) for msg in state.messages)


def _format_messages(messages: list[ChatMessage]) -> str:
    return "\n".join(f"{msg.role.upper()}: {msg.content}" for msg in messages)


def _fallback_compact_summary(existing_summary: str, older_messages: list[ChatMessage], max_chars: int = 800) -> str:
    """Deterministic extractive fallback when LLM summarization is unavailable."""
    snippets: list[str] = []
    if existing_summary.strip():
        snippets.append(existing_summary.strip())
    for msg in older_messages:
        short = " ".join(msg.content.split())
        if len(short) > 140:
            short = short[:137].rstrip() + "..."
        snippets.append(f"{msg.role.capitalize()}: {short}")
    combined = " | ".join(snippets)
    if len(combined) > max_chars:
        return combined[-max_chars:].lstrip(" |")
    return combined


class ConversationMemory:
    """Manages rolling chat turns and summarizes older turns when limits are exceeded."""

    def __init__(self, config: AgentConfig | None = None, *, llm: LLMProvider | None = None) -> None:
        self._config = config or AgentConfig()
        self._llm = llm

    def append_turn(
        self,
        state: ConversationState,
        *,
        user_question: str,
        assistant_answer: str,
    ) -> ConversationState:
        """Append a completed turn and compact older turns if configured limits are exceeded."""
        updated = state.model_copy(deep=True)
        updated.messages.append(ChatMessage(role="user", content=user_question.strip()))
        updated.messages.append(ChatMessage(role="assistant", content=assistant_answer.strip()))
        return self.compact(updated)

    def compact(self, state: ConversationState) -> ConversationState:
        """Summarize older messages while retaining the most recent window verbatim."""
        needs_compaction = (
            len(state.messages) > self._config.memory_max_messages
            or _total_chars(state) > self._config.memory_max_chars
        )
        if not needs_compaction or len(state.messages) <= self._config.memory_keep_recent:
            return state

        keep_count = self._config.memory_keep_recent
        older = state.messages[:-keep_count]
        recent = state.messages[-keep_count:]

        new_summary = self._summarize(state.summary, older)
        logger.info(
            "Conversation memory compacted",
            extra={
                "summarized_messages": len(older),
                "retained_messages": len(recent),
                "summary_chars": len(new_summary),
            },
        )
        return ConversationState(messages=recent, summary=new_summary)

    def _summarize(self, existing_summary: str, older_messages: list[ChatMessage]) -> str:
        if self._llm is None:
            return _fallback_compact_summary(existing_summary, older_messages)

        user_prompt_parts: list[str] = []
        if existing_summary.strip():
            user_prompt_parts.append(f"EXISTING SUMMARY:\n{existing_summary.strip()}")
        user_prompt_parts.append(f"OLDER TURNS TO FOLD IN:\n{_format_messages(older_messages)}")

        try:
            summary = self._llm.generate(
                system_prompt=SUMMARIZE_MEMORY_SYSTEM,
                user_prompt="\n\n".join(user_prompt_parts),
            )
            cleaned = summary.strip()
            if cleaned:
                return cleaned
        except Exception as exc:
            logger.warning(
                "Conversation summarization failed; using extractive fallback",
                extra={"error_type": type(exc).__name__},
            )
        return _fallback_compact_summary(existing_summary, older_messages)

    @staticmethod
    def format_for_analysis(state: ConversationState, *, max_recent: int = 4) -> str:
        """Render concise history context for query analysis only."""
        parts: list[str] = []
        if state.summary.strip():
            parts.append(f"Summary: {state.summary.strip()}")
        if state.messages:
            recent = state.messages[-max_recent:]
            parts.append(_format_messages(recent))
        return "\n".join(parts)

    @staticmethod
    def format_for_answer(
        state: ConversationState,
        *,
        uses_conversation_context: bool,
        max_recent: int = 4,
    ) -> str:
        """Provide history ONLY when the query actually depends on prior turns.

        Prevents unrelated earlier topics from contaminating retrieval or answer grounding.
        """
        if not uses_conversation_context:
            return ""
        return ConversationMemory.format_for_analysis(state, max_recent=max_recent)
