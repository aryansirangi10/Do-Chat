"""Chat workspace with SSE streaming, citations, doc filter, compare, and summarize tabs."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.api.chat import ChatAPI
from frontend.api.client import APIError
from frontend.components.chat_panel import execute_streaming_question, render_chat_messages
from frontend.components.citation_panel import render_citation_panel
from frontend.components.status_indicator import render_error_banner
from frontend.utils.formatting import sanitize_display_filename
from frontend.utils.session import can_do


def render_chat_workspace_view(
    *,
    documents: list[dict[str, Any]],
    chat_api: ChatAPI,
) -> None:
    st.header("Chat Workspace")

    can_chat = can_do(st.session_state, "chat:query")
    doc_labels = {
        str(d["document_id"]): sanitize_display_filename(str(d.get("filename", "document.pdf")))
        for d in documents
    }
    doc_ids = list(doc_labels.keys())

    tab_chat, tab_compare, tab_summarize = st.tabs(["Grounded Chat", "Compare PDFs", "Summarize"])

    with tab_chat:
        top_left, top_right = st.columns([3, 1])
        with top_left:
            selected_filter_ids = st.multiselect(
                "Filter retrieval to specific documents (optional)",
                options=doc_ids,
                format_func=lambda did: doc_labels.get(did, did),
                key="chat_doc_filter",
            )
        with top_right:
            active_cid = st.session_state.get("active_conversation_id")
            if active_cid and can_chat and st.button("Delete chat", use_container_width=True, key="chat_del_conv"):
                st.session_state["pending_delete_conv_id"] = active_cid

        if active_cid and st.session_state.get("pending_delete_conv_id") == active_cid:
            st.warning("Confirm deletion of this conversation?")
            c_yes, c_no = st.columns(2)
            with c_yes:
                if st.button("Confirm delete", type="primary", key="chat_del_confirm"):
                    try:
                        chat_api.delete_conversation(active_cid)
                        st.session_state["active_conversation_id"] = None
                        st.session_state["chat_messages"] = []
                        st.session_state["last_response_meta"] = None
                        st.session_state["pending_delete_conv_id"] = None
                        st.rerun()
                    except APIError as exc:
                        render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)
            with c_no:
                if st.button("Cancel", key="chat_del_cancel"):
                    st.session_state["pending_delete_conv_id"] = None
                    st.rerun()

        chat_col, cite_col = st.columns([1.65, 1])
        with chat_col:
            render_chat_messages(st.session_state.get("chat_messages") or [])

            if not can_chat:
                st.info("Your workspace role (`viewer`) is read-only. Asking questions requires `member` or higher.")
            else:
                question = st.chat_input("Ask a question about your indexed PDFs...")
                if question and question.strip():
                    clean_q = question.strip()
                    result = execute_streaming_question(
                        chat_api,
                        question=clean_q,
                        conversation_id=st.session_state.get("active_conversation_id"),
                        document_ids=selected_filter_ids or None,
                    )
                    if result is not None:
                        st.session_state["active_conversation_id"] = result.get("conversation_id")
                        msgs = list(st.session_state.get("chat_messages") or [])
                        msgs.append({"role": "user", "content": clean_q})
                        msgs.append({"role": "assistant", "content": str(result.get("answer", ""))})
                        st.session_state["chat_messages"] = msgs
                        st.session_state["last_response_meta"] = result
                        st.rerun()

        with cite_col:
            render_citation_panel(st.session_state.get("last_response_meta"))

    with tab_compare:
        st.subheader("Multi-PDF Comparison")
        if not can_chat:
            st.info("Comparison requires `member` role or higher.")
        elif len(doc_ids) < 2:
            st.info("Upload at least two PDF documents in this workspace to compare them.")
        else:
            picked = st.multiselect(
                "Select 2 to 10 documents to compare",
                options=doc_ids,
                format_func=lambda did: doc_labels.get(did, did),
                max_selections=10,
                key="compare_doc_select",
            )
            aspect = st.text_input(
                "Comparison focus",
                value="key findings, metrics, and differences",
                key="compare_aspect",
            )
            if st.button("Compare Documents", type="primary", key="compare_submit"):
                if len(picked) < 2:
                    st.warning("Please select at least two documents.")
                else:
                    with st.spinner("Comparing selected PDFs with grounding verification..."):
                        try:
                            resp = chat_api.compare(
                                document_ids=picked,
                                aspect=aspect.strip() or "key findings, metrics, and differences",
                                include_trace=True,
                            )
                            st.session_state["last_response_meta"] = resp
                            st.text(str(resp.get("answer", "")))
                            render_citation_panel(resp)
                        except APIError as exc:
                            render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)

    with tab_summarize:
        st.subheader("Multi-Document Summarization")
        if not can_chat:
            st.info("Summarization requires `member` role or higher.")
        elif not doc_ids:
            st.info("Upload at least one PDF document to summarize.")
        else:
            picked_sum = st.multiselect(
                "Select documents (leave empty to summarize all workspace documents)",
                options=doc_ids,
                format_func=lambda did: doc_labels.get(did, did),
                key="summarize_doc_select",
            )
            focus = st.text_input(
                "Summary focus",
                value="key findings, figures, and conclusions",
                key="summarize_focus",
            )
            if st.button("Generate Summary", type="primary", key="summarize_submit"):
                with st.spinner("Generating grounded summary..."):
                    try:
                        resp = chat_api.summarize(
                            document_ids=picked_sum or None,
                            focus=focus.strip() or "key findings, figures, and conclusions",
                            include_trace=True,
                        )
                        st.session_state["last_response_meta"] = resp
                        st.text(str(resp.get("answer", "")))
                        render_citation_panel(resp)
                    except APIError as exc:
                        render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)
