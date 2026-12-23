"""Main dashboard view: welcome, metrics, upload, recent docs, conversations, quick actions."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.api.documents import DocumentsAPI
from frontend.components.document_list import render_document_list
from frontend.components.upload_panel import render_upload_panel
from frontend.utils.formatting import format_timestamp, safe_plain_text
from frontend.utils.session import can_do


def render_dashboard_view(
    *,
    documents: list[dict[str, Any]],
    conversations: list[dict[str, Any]],
    documents_api: DocumentsAPI,
    max_upload_mb: int,
) -> None:
    user = st.session_state.get("user") or {}
    name = safe_plain_text(user.get("display_name") or "there")
    role = safe_plain_text(st.session_state.get("active_role", "viewer")).upper()

    st.header(f"Welcome back, {name}")
    st.caption(f"Workspace role: {role} · Manage PDFs, run grounded queries, and inspect verified citations.")

    total_pages = sum(int(d.get("total_pages") or 0) for d in documents)
    total_chunks = sum(int(d.get("chunk_count") or 0) for d in documents)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents", len(documents))
    m2.metric("Indexed Pages", total_pages)
    m3.metric("Indexed Chunks", total_chunks)
    m4.metric("Conversations", len(conversations))

    st.divider()

    # Quick actions
    q1, q2, q3 = st.columns(3)
    with q1:
        if st.button("Open Chat Workspace", type="primary", use_container_width=True, key="dash_go_chat"):
            st.session_state["current_page"] = "chat"
            st.rerun()
    with q2:
        if st.button("Manage Documents", use_container_width=True, key="dash_go_docs"):
            st.session_state["current_page"] = "documents"
            st.rerun()
    with q3:
        if st.button("Manage Workspace", use_container_width=True, key="dash_go_ws"):
            st.session_state["current_page"] = "workspace"
            st.rerun()

    st.divider()

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Upload PDFs")
        if render_upload_panel(
            documents_api,
            max_upload_mb=max_upload_mb,
            can_upload=can_do(st.session_state, "doc:write"),
            key_prefix="dash_upload",
        ):
            st.rerun()

        st.subheader("Recent Documents")
        if render_document_list(
            documents,
            documents_api,
            can_delete=can_do(st.session_state, "doc:delete"),
            max_items=5,
            key_prefix="dash_docs",
        ):
            st.rerun()

    with right:
        st.subheader("Recent Conversations")
        if not conversations:
            st.info("No conversations started yet. Open the Chat Workspace to ask a question.")
        else:
            for conv in conversations[:6]:
                with st.container(border=True):
                    st.text(safe_plain_text(conv.get("title", "Untitled"), max_len=60))
                    st.caption(
                        f"{conv.get('message_count', 0)} messages · "
                        f"Updated {format_timestamp(conv.get('updated_at'))}"
                    )
