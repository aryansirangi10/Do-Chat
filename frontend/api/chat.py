"""Chat, SSE streaming, compare, summarize, and conversations API wrapper."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from frontend.api.client import APIClient, SSEEvent


class ChatAPI:
    def __init__(self, client: APIClient) -> None:
        self._client = client

    def ask(
        self,
        *,
        question: str,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
        include_trace: bool = False,
    ) -> dict[str, Any]:
        return self._client.request(
            "POST",
            "/api/v1/chat",
            json_body={
                "question": question,
                "conversation_id": conversation_id,
                "document_ids": document_ids or None,
                "include_trace": include_trace,
            },
        )

    def stream_ask(
        self,
        *,
        question: str,
        conversation_id: str | None = None,
        document_ids: list[str] | None = None,
        include_trace: bool = True,
    ) -> Iterator[SSEEvent]:
        return self._client.stream_sse(
            "/api/v1/chat/stream",
            json_body={
                "question": question,
                "conversation_id": conversation_id,
                "document_ids": document_ids or None,
                "include_trace": include_trace,
            },
        )

    def compare(
        self,
        *,
        document_ids: list[str],
        aspect: str,
        conversation_id: str | None = None,
        include_trace: bool = False,
    ) -> dict[str, Any]:
        return self._client.request(
            "POST",
            "/api/v1/chat/compare",
            json_body={
                "document_ids": document_ids,
                "aspect": aspect,
                "conversation_id": conversation_id,
                "include_trace": include_trace,
            },
        )

    def summarize(
        self,
        *,
        document_ids: list[str] | None,
        focus: str,
        conversation_id: str | None = None,
        include_trace: bool = False,
    ) -> dict[str, Any]:
        return self._client.request(
            "POST",
            "/api/v1/chat/summarize",
            json_body={
                "document_ids": document_ids or None,
                "focus": focus,
                "conversation_id": conversation_id,
                "include_trace": include_trace,
            },
        )

    def list_conversations(self) -> dict[str, Any]:
        return self._client.request("GET", "/api/v1/conversations")

    def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        return self._client.request("GET", f"/api/v1/conversations/{conversation_id}")

    def delete_conversation(self, conversation_id: str) -> dict[str, Any]:
        return self._client.request("DELETE", f"/api/v1/conversations/{conversation_id}")
