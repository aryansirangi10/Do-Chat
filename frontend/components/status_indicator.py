"""Native Streamlit status indicators (zero unsafe HTML)."""

from __future__ import annotations

import streamlit as st

from frontend.utils.formatting import safe_plain_text


def render_backend_status(*, api_ok: bool, persistence_mode: str = "", auth_mode: str = "") -> None:
    if api_ok:
        detail = f"API online · Storage: {safe_plain_text(persistence_mode or 'unknown')} · Auth: {safe_plain_text(auth_mode or 'unknown')}"
        st.success(detail)
    else:
        st.error("Backend API unreachable. Start FastAPI and refresh.")


def render_error_banner(message: str, *, error_code: str | None = None, request_id: str | None = None) -> None:
    parts = [safe_plain_text(message)]
    meta = []
    if error_code:
        meta.append(f"code={safe_plain_text(error_code)}")
    if request_id:
        meta.append(f"req={safe_plain_text(request_id)}")
    st.error(" ".join(parts))
    if meta:
        st.caption(" · ".join(meta))


def render_role_badge(role: str) -> None:
    clean_role = safe_plain_text(role or "viewer").upper()
    st.caption(f"Role: {clean_role}")
