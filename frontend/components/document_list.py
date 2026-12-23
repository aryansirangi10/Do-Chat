"""Document library display with metadata inspection and confirmation-gated deletion."""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend.api.client import APIError
from frontend.api.documents import DocumentsAPI
from frontend.components.status_indicator import render_error_banner
from frontend.utils.formatting import format_bytes, format_timestamp, sanitize_display_filename


def render_document_list(
    documents: list[dict[str, Any]],
    documents_api: DocumentsAPI,
    *,
    can_delete: bool = False,
    max_items: int | None = None,
    key_prefix: str = "docs",
) -> bool:
    """Render workspace document library. Returns True when a document was deleted."""
    if not documents:
        st.info("No documents uploaded in this workspace yet.")
        return False

    shown = documents[:max_items] if max_items is not None else documents
    deleted_any = False

    for doc in shown:
        doc_id = str(doc.get("document_id", ""))
        fname = sanitize_display_filename(str(doc.get("filename", "document.pdf")))
        pages = doc.get("total_pages", "?")
        chunks = doc.get("chunk_count", "?")
        size_str = format_bytes(int(doc.get("size_bytes") or 0))
        created = format_timestamp(doc.get("created_at"))
        ocr_used = "Yes" if doc.get("ocr_used") else "No"
        tables = int(doc.get("tables_extracted") or 0)

        with st.container(border=True):
            cols = st.columns([5, 2, 1])
            with cols[0]:
                st.text(fname)
                st.caption(f"{pages} pages · {chunks} chunks · {size_str} · Uploaded {created}")
            with cols[1]:
                st.caption("Status: Ready")
            with cols[2]:
                if can_delete and st.button("Delete", key=f"{key_prefix}_del_{doc_id}"):
                    st.session_state["pending_delete_doc_id"] = doc_id

            with st.expander("Document details", expanded=False):
                st.caption(f"Document ID: {doc_id}")
                st.caption(f"Tables extracted: {tables} · OCR used: {ocr_used}")
                st.caption(f"SHA-256: {str(doc.get('sha256', ''))[:16]}...")
                warnings = doc.get("warnings") or []
                if warnings:
                    st.warning("Extraction notes:")
                    for w in warnings:
                        st.caption(f"• {w}")

            if can_delete and st.session_state.get("pending_delete_doc_id") == doc_id:
                st.warning(f"Confirm permanent deletion of '{fname}' and all its indexed chunks?")
                c_yes, c_no = st.columns(2)
                with c_yes:
                    if st.button("Confirm delete", type="primary", key=f"{key_prefix}_confirm_{doc_id}"):
                        try:
                            documents_api.delete_document(doc_id)
                            st.session_state["pending_delete_doc_id"] = None
                            st.success(f"Deleted {fname}.")
                            deleted_any = True
                        except APIError as exc:
                            render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)
                with c_no:
                    if st.button("Cancel", key=f"{key_prefix}_cancel_{doc_id}"):
                        st.session_state["pending_delete_doc_id"] = None
                        st.rerun()

    return deleted_any
