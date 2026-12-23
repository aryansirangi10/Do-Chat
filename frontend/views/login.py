"""Login view (never persists or logs passwords or tokens)."""

from __future__ import annotations

import streamlit as st

from frontend.api.auth import AuthAPI
from frontend.api.client import APIError
from frontend.components.status_indicator import render_error_banner
from frontend.utils.session import store_token_pair


def render_login_view(auth_api: AuthAPI) -> None:
    _, center, _ = st.columns([1, 1.4, 1])
    with center:
        st.title("DocChat")
        st.caption("Enterprise Agentic RAG Knowledge Intelligence")

        notice = st.session_state.pop("session_notice", None) if "session_notice" in st.session_state else None
        if notice:
            st.info(notice)

        with st.form("login_form", clear_on_submit=True):
            st.subheader("Sign in")
            email = st.text_input("Email address", placeholder="you@company.com")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submitted = st.form_submit_button("Sign in", type="primary", use_container_width=True)

        if submitted:
            if not email.strip() or not password:
                st.warning("Please enter both your email address and password.")
            else:
                try:
                    payload = auth_api.login(email=email, password=password)
                    store_token_pair(st.session_state, payload)
                    st.session_state["current_page"] = "dashboard"
                    st.rerun()
                except APIError as exc:
                    render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)

        st.divider()
        if st.button("Need an account? Create one", use_container_width=True, key="go_register"):
            st.session_state["auth_mode"] = "register"
            st.rerun()
