"""Settings, backend health/readiness, and transparent security posture view."""

from __future__ import annotations

import streamlit as st

from frontend.api.auth import AuthAPI
from frontend.api.client import APIError
from frontend.components.status_indicator import render_backend_status
from frontend.config import FrontendConfig
from frontend.utils.formatting import safe_plain_text


def render_settings_view(*, auth_api: AuthAPI, config: FrontendConfig) -> None:
    st.header("Settings & System Status")

    st.subheader("Backend Connectivity")
    st.caption(f"Configured API URL: {safe_plain_text(config.api_base_url)}")
    try:
        ready = auth_api.ready()
        render_backend_status(
            api_ok=True,
            persistence_mode=str(ready.get("persistence_mode", "unknown")),
            auth_mode=str((ready.get("checks") or {}).get("auth_provider", "unknown")),
        )
        with st.expander("Subsystem Readiness Checks", expanded=False):
            st.json(ready.get("checks") or {})
    except APIError as exc:
        render_backend_status(api_ok=False)
        st.caption(exc.message)

    st.divider()
    st.subheader("Account Session")
    user = st.session_state.get("user") or {}
    st.text(f"Name: {safe_plain_text(user.get('display_name', '—'))}")
    st.text(f"Email: {safe_plain_text(user.get('email', '—'))}")
    st.text(f"Active Role: {safe_plain_text(st.session_state.get('active_role', 'viewer')).upper()}")
    st.caption("Access tokens and refresh tokens are intentionally hidden and never logged or displayed.")

    st.divider()
    st.subheader("Security Architecture Notes")
    st.info(
        "Streamlit keeps tokens in server-side WebSocket `st.session_state`. This is suitable "
        "for local/portfolio demos, but is NOT equivalent to hardened `HttpOnly; Secure; SameSite` "
        "browser cookies with CSRF double-submit tokens. All authorization, PDF validation, "
        "and workspace isolation are enforced authoritatively by FastAPI and PostgreSQL RLS."
    )
