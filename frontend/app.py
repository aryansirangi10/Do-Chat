"""Main DocChat Streamlit application consuming the FastAPI backend exclusively."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from frontend.api.auth import AuthAPI
from frontend.api.chat import ChatAPI
from frontend.api.client import APIClient, APIError
from frontend.api.documents import DocumentsAPI
from frontend.api.workspaces import WorkspacesAPI
from frontend.components.document_list import render_document_list
from frontend.components.sidebar import render_sidebar
from frontend.components.status_indicator import render_error_banner
from frontend.components.upload_panel import render_upload_panel
from frontend.config import load_frontend_config
from frontend.utils.session import (
    can_do,
    clear_auth_session,
    init_session,
    is_authenticated,
    store_token_pair,
)
from frontend.views.chat_workspace import render_chat_workspace_view
from frontend.views.dashboard import render_dashboard_view
from frontend.views.evaluation import render_evaluation_view
from frontend.views.login import render_login_view
from frontend.views.register import render_register_view
from frontend.views.settings import render_settings_view
from frontend.views.workspace import render_workspace_view

_THEME_CSS_PATH = Path(__file__).resolve().parent / "styles" / "theme.css"


def _load_static_theme() -> None:
    """Inject static trusted CSS theme only (never interpolates dynamic content)."""
    if _THEME_CSS_PATH.is_file():
        css = _THEME_CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _build_api_services(base_url: str, timeout: float, stream_timeout: float):
    def _on_refreshed(payload: dict) -> None:
        store_token_pair(st.session_state, payload)

    def _on_expired() -> None:
        clear_auth_session(st.session_state, notice="Your session expired. Please sign in again.")

    client = APIClient(
        base_url=base_url,
        timeout_seconds=timeout,
        stream_timeout_seconds=stream_timeout,
        get_access_token=lambda: st.session_state.get("access_token"),
        get_refresh_token=lambda: st.session_state.get("refresh_token"),
        get_workspace_id=lambda: st.session_state.get("active_workspace_id"),
        on_tokens_refreshed=_on_refreshed,
        on_session_expired=_on_expired,
    )
    return AuthAPI(client), WorkspacesAPI(client), DocumentsAPI(client), ChatAPI(client)


def main() -> None:
    config = load_frontend_config()
    st.set_page_config(
        page_title=config.app_title,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _load_static_theme()
    init_session(st.session_state)

    auth_api, workspaces_api, documents_api, chat_api = _build_api_services(
        config.api_base_url,
        config.request_timeout_seconds,
        config.stream_timeout_seconds,
    )

    if not is_authenticated(st.session_state):
        if (
            config.local_no_login
            and config.local_auto_email
            and config.local_auto_password
        ):
            try:
                pair = auth_api.login(
                    email=config.local_auto_email,
                    password=config.local_auto_password,
                )
            except APIError as login_exc:
                if login_exc.status_code == 401:
                    try:
                        pair = auth_api.register(
                            email=config.local_auto_email,
                            password=config.local_auto_password,
                            display_name="Local User",
                            workspace_name="Default Workspace",
                        )
                    except APIError as reg_exc:
                        render_error_banner(
                            reg_exc.message,
                            error_code=reg_exc.error_code,
                            request_id=reg_exc.request_id,
                        )
                        return
                else:
                    render_error_banner(
                        login_exc.message,
                        error_code=login_exc.error_code,
                        request_id=login_exc.request_id,
                    )
                    return
            store_token_pair(st.session_state, pair)
            st.rerun()
        if st.session_state.get("auth_mode") == "register":
            render_register_view(auth_api)
        else:
            render_login_view(auth_api)
        return

    # Refresh profile + workspace list safely so role changes reflect immediately.
    try:
        profile = auth_api.me()
        st.session_state["user"] = profile
        st.session_state["active_workspace_id"] = profile.get("active_workspace_id")
        st.session_state["active_role"] = profile.get("active_role", "viewer")

        ws_resp = workspaces_api.list_workspaces()
        st.session_state["workspaces"] = list(ws_resp.get("workspaces") or [])
    except APIError as exc:
        if exc.status_code == 401:
            clear_auth_session(st.session_state, notice="Your session expired. Please sign in again.")
            st.rerun()
        render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)
        return

    # Fetch workspace-scoped documents & conversations from backend.
    documents = []
    conversations = []
    try:
        documents = list(documents_api.list_documents().get("documents") or [])
    except APIError as exc:
        render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)

    try:
        conversations = list(chat_api.list_conversations().get("conversations") or [])
    except APIError as exc:
        render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)

    render_sidebar(
        auth_api=auth_api,
        chat_api=chat_api,
        documents_count=len(documents),
        conversations=conversations,
        hide_logout=config.local_no_login,
    )

    page = st.session_state.get("current_page", "dashboard")
    if page == "dashboard":
        render_dashboard_view(
            documents=documents,
            conversations=conversations,
            documents_api=documents_api,
            max_upload_mb=config.max_upload_mb,
        )
    elif page == "chat":
        render_chat_workspace_view(documents=documents, chat_api=chat_api)
    elif page == "documents":
        st.header("Document Library")
        if render_upload_panel(
            documents_api,
            max_upload_mb=config.max_upload_mb,
            can_upload=can_do(st.session_state, "doc:write"),
            key_prefix="docs_page_upload",
        ):
            st.rerun()
        st.divider()
        if render_document_list(
            documents,
            documents_api,
            can_delete=can_do(st.session_state, "doc:delete"),
            key_prefix="docs_page_list",
        ):
            st.rerun()
    elif page == "workspace":
        render_workspace_view(workspaces_api)
    elif page == "evaluation":
        render_evaluation_view()
    elif page == "settings":
        render_settings_view(auth_api=auth_api, config=config)


if __name__ == "__main__":
    main()
