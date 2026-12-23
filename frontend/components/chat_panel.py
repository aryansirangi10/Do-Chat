"""XSS-safe chat panel integrating SSE progress streaming and verified answer rendering."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.api.chat import ChatAPI
from frontend.api.client import APIError
from frontend.components.status_indicator import render_error_banner
from frontend.utils.formatting import safe_plain_text

_NODE_LABELS: dict[str, str] = {
    "started": "Starting agent workflow...",
    "analyze_query": "Analyzing question intent...",
    "retrieve": "Running hybrid retrieval...",
    "grade_relevance": "Grading document relevance...",
    "rewrite_query": "Rewriting query for better recall...",
    "build_context": "Building token-bounded context...",
    "generate_answer": "Drafting grounded answer...",
    "validate_grounding": "Verifying factual grounding...",
    "validate_citations": "Checking citation accuracy...",
    "final_response": "Finalizing verified response...",
}


def render_chat_messages(messages: list[dict[str, str]]) -> None:
    """Render conversation history using native XSS-safe Streamlit chat bubbles."""
    if not messages:
        st.info("Ask a question about your uploaded documents to start this conversation.")
        return
    for msg in messages:
        role = msg.get("role", "assistant")
        content = safe_plain_text(msg.get("content", ""))
        avatar_role = "user" if role == "user" else "assistant"
        with st.chat_message(avatar_role):
            # st.text prevents raw HTML/script execution for untrusted user/document content.
            st.text(content)


def execute_streaming_question(
    chat_api: ChatAPI,
    *,
    question: str,
    conversation_id: str | None,
    document_ids: list[str] | None,
) -> dict[str, Any] | None:
    """Consume FastAPI SSE stream, showing progress without exposing unverified draft tokens."""
    final_payload: dict[str, Any] | None = None
    verified_citations: list[dict[str, Any]] = []
    stream_error: dict[str, Any] | None = None

    with st.status("Processing question through verified RAG pipeline...", expanded=True) as status_box:
        try:
            for event in chat_api.stream_ask(
                question=question,
                conversation_id=conversation_id,
                document_ids=document_ids,
                include_trace=True,
            ):
                if event.event == "progress":
                    node = str(event.data.get("node", ""))
                    label = _NODE_LABELS.get(node, f"Step: {safe_plain_text(node)}")
                    st.write(label)
                elif event.event == "citations":
                    verified_citations = list(event.data.get("citations") or [])
                elif event.event == "answer":
                    final_payload = dict(event.data)
                    if verified_citations and not final_payload.get("citations"):
                        final_payload["citations"] = verified_citations
                elif event.event == "error":
                    stream_error = dict(event.data)
                elif event.event == "done":
                    final_status = str(event.data.get("status", "completed"))
                    if final_status == "error":
                        status_box.update(label="Request failed", state="error", expanded=True)
                    elif final_status == "fallback":
                        status_box.update(label="Completed with safe fallback", state="complete", expanded=False)
                    else:
                        status_box.update(label="Verified answer ready", state="complete", expanded=False)
        except APIError as exc:
            status_box.update(label="Stream interrupted", state="error", expanded=True)
            render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)
            return None

    if stream_error:
        render_error_banner(
            str(stream_error.get("message", "Unable to generate a response.")),
            error_code=str(stream_error.get("error_code", "STREAM_ERROR")),
        )
        return None

    if final_payload is None:
        st.warning("The stream ended before a verified answer arrived. Please retry.")
        return None

    return final_payload
