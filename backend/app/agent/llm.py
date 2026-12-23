"""LLM provider protocol, lazy Gemini provider, and safe JSON parsing utilities."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from typing import Protocol, runtime_checkable

from langchain_core.messages import HumanMessage, SystemMessage

from backend.app.core.config import AgentConfig
from backend.app.core.exceptions import LLMProviderError
from backend.app.core.logging import get_logger

logger = get_logger(__name__)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.DOTALL)


@runtime_checkable
class LLMProvider(Protocol):
    """Abstract text-generation interface enabling lazy Gemini use and deterministic unit tests."""

    @property
    def model_name(self) -> str: ...

    def generate(self, *, system_prompt: str, user_prompt: str) -> str: ...

    def stream(self, *, system_prompt: str, user_prompt: str) -> Iterator[str]: ...


def extract_json_object(raw_text: str) -> dict:
    """Extract and parse a JSON object from LLM text, tolerating accidental markdown fences."""
    cleaned = raw_text.strip()
    cleaned = _JSON_FENCE_RE.sub("", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise ValueError("Model output did not contain a valid JSON object.")


def _extract_message_text(content: object) -> str:
    """Normalize LangChain AIMessage content (string or multimodal list) into plain text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts).strip()
    return str(content).strip()


class GeminiLLMProvider:
    """Lazy-initialized Google Gemini provider via ``langchain-google-genai``.

    Reads credentials strictly from environment variables (``DOCHAT_AGENT_GOOGLE_API_KEY``
    or ``GOOGLE_API_KEY``) and never logs or exposes secret values.
    """

    def __init__(self, config: AgentConfig | None = None) -> None:
        self._config = config or AgentConfig()
        self._client = None

    @property
    def model_name(self) -> str:
        return self._config.gemini_model

    @property
    def is_loaded(self) -> bool:
        return self._client is not None

    def _resolve_api_key(self) -> str:
        key = self._config.google_api_key or os.getenv("GOOGLE_API_KEY")
        if not key or not key.strip():
            raise LLMProviderError(
                "Missing GOOGLE_API_KEY in environment configuration.",
                public_message="The language model API key is not configured.",
                code="LLM_API_KEY_MISSING",
            )
        return key.strip()

    def _get_client(self):
        if self._client is None:
            api_key = self._resolve_api_key()
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI

                self._client = ChatGoogleGenerativeAI(
                    model=self._config.gemini_model,
                    google_api_key=api_key,
                    temperature=self._config.temperature,
                    max_output_tokens=self._config.max_output_tokens,
                    timeout=self._config.request_timeout_seconds,
                )
                logger.info("Gemini client initialized", extra={"model": self._config.gemini_model})
            except LLMProviderError:
                raise
            except Exception as exc:
                raise LLMProviderError(
                    f"Failed initializing Gemini client ({type(exc).__name__}).",
                    public_message="Unable to initialize the language model service.",
                    code="LLM_INIT_FAILED",
                ) from exc
        return self._client

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        client = self._get_client()
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        try:
            response = client.invoke(messages)
            return _extract_message_text(response.content)
        except LLMProviderError:
            raise
        except Exception as exc:
            logger.error(
                "Gemini invoke failed",
                extra={"model": self._config.gemini_model, "error_type": type(exc).__name__},
            )
            raise LLMProviderError(
                f"Gemini call failed ({type(exc).__name__}).",
                public_message="The language model service failed to generate a response.",
                code="LLM_CALL_FAILED",
            ) from exc

    def stream(self, *, system_prompt: str, user_prompt: str) -> Iterator[str]:
        client = self._get_client()
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        try:
            for chunk in client.stream(messages):
                text = _extract_message_text(chunk.content)
                if text:
                    yield text
        except LLMProviderError:
            raise
        except Exception as exc:
            logger.error(
                "Gemini stream failed",
                extra={"model": self._config.gemini_model, "error_type": type(exc).__name__},
            )
            raise LLMProviderError(
                f"Gemini stream failed ({type(exc).__name__}).",
                public_message="The language model service failed while streaming a response.",
                code="LLM_STREAM_FAILED",
            ) from exc
