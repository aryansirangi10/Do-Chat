"""Registration view (server enforces authoritative password policy)."""

from __future__ import annotations

import streamlit as st

from frontend.api.auth import AuthAPI
from frontend.api.client import APIError
from frontend.components.status_indicator import render_error_banner
from frontend.utils.session import store_token_pair


def render_register_view(auth_api: AuthAPI) -> None:
    _, center, _ = st.columns([1, 1.4, 1])
    with center:
        st.title("DocChat")
        st.caption("Create your workspace account")

        with st.form("register_form", clear_on_submit=True):
            st.subheader("Register")
            display_name = st.text_input("Full name", placeholder="Alice Chen")
            email = st.text_input("Work email", placeholder="alice@company.com")
            workspace_name = st.text_input("Workspace name (optional)", placeholder="Acme Knowledge Base")
            password = st.text_input("Password", type="password", placeholder="12+ chars, upper/lower/digit/symbol")
            confirm = st.text_input("Confirm password", type="password")
            st.caption("Password policy: minimum 12 characters with uppercase, lowercase, number, and special character.")
            submitted = st.form_submit_button("Create account", type="primary", use_container_width=True)

        if submitted:
            if not display_name.strip() or not email.strip() or not password:
                st.warning("Please complete all required fields.")
            elif password != confirm:
                st.error("Passwords do not match.")
            else:
                try:
                    payload = auth_api.register(
                        email=email,
                        password=password,
                        display_name=display_name,
                        workspace_name=workspace_name or None,
                    )
                    store_token_pair(st.session_state, payload)
                    st.session_state["current_page"] = "dashboard"
                    st.rerun()
                except APIError as exc:
                    render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)

        st.divider()
        if st.button("Already have an account? Sign in", use_container_width=True, key="go_login"):
            st.session_state["auth_mode"] = "login"
            st.rerun()
