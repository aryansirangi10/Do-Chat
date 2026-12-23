"""PDF upload panel with client-side pre-validation and backend progress feedback."""

from __future__ import annotations

import streamlit as st

from frontend.api.client import APIError
from frontend.api.documents import DocumentsAPI
from frontend.components.status_indicator import render_error_banner
from frontend.utils.formatting import format_bytes, sanitize_display_filename, validate_upload_file


def render_upload_panel(
    documents_api: DocumentsAPI,
    *,
    max_upload_mb: int = 25,
    can_upload: bool = True,
    key_prefix: str = "upload",
) -> bool:
    """Render PDF uploader. Returns True when one or more documents were uploaded."""
    if not can_upload:
        st.info("Your current workspace role is read-only (`viewer`). Uploading PDFs requires `member` or higher.")
        return False

    uploaded_files = st.file_uploader(
        f"Upload PDF documents (max {max_upload_mb} MB each)",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"{key_prefix}_pdf_files",
    )

    if not uploaded_files:
        return False

    st.caption(f"{len(uploaded_files)} file(s) selected for validation and indexing.")
    if not st.button("Validate & Upload PDFs", type="primary", key=f"{key_prefix}_submit"):
        return False

    progress = st.progress(0, text="Preparing uploads...")
    uploaded_any = False
    total = len(uploaded_files)

    for idx, file_obj in enumerate(uploaded_files, start=1):
        display_name = sanitize_display_filename(file_obj.name)
        data = file_obj.getvalue()
        progress.progress((idx - 1) / total, text=f"Validating {display_name}...")

        validation_error = validate_upload_file(data, file_obj.name, max_upload_mb=max_upload_mb)
        if validation_error:
            st.error(f"{display_name}: {validation_error}")
            continue

        progress.progress((idx - 0.5) / total, text=f"Uploading & indexing {display_name} ({format_bytes(len(data))})...")
        try:
            result = documents_api.upload(filename=display_name, data=data)
            doc = result.get("document") or {}
            if result.get("deduplicated"):
                st.info(
                    f"Already indexed: {display_name} "
                    f"({doc.get('total_pages', '?')} pages, {doc.get('chunk_count', '?')} chunks) — reused existing record."
                )
            else:
                st.success(
                    f"Indexed {display_name} — {doc.get('total_pages', '?')} page(s), "
                    f"{doc.get('chunk_count', '?')} chunk(s), {doc.get('tables_extracted', 0)} table(s)."
                )
            warnings = doc.get("warnings") or []
            for warn in warnings:
                st.caption(f"Note: {warn}")
            uploaded_any = True
        except APIError as exc:
            render_error_banner(f"{display_name}: {exc.message}", error_code=exc.error_code, request_id=exc.request_id)

    progress.progress(1.0, text="Upload batch finished.")
    return uploaded_any
