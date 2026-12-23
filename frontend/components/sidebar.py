"""Modern SaaS sidebar: branding, workspace switcher, navigation, history search, logout."""

from __future__ import annotations

import contextlib
from typing import Any

import streamlit as st

from frontend.api.auth import AuthAPI
from frontend.api.chat import ChatAPI
from frontend.api.client import APIError
from frontend.utils.formatting import safe_plain_text
from frontend.utils.session import clear_auth_session, switch_workspace

_NAV_ITEMS = [
    ("dashboard", "Dashboard"),
    ("chat", "Chat Workspace"),
    ("documents", "Documents"),
    ("workspace", "Workspaces & Team"),
    ("evaluation", "Evaluation (Stage 8)"),
    ("settings", "Settings & Status"),
]


def render_sidebar(
    *,
    auth_api: AuthAPI,
    chat_api: ChatAPI,
    documents_count: int,
    conversations: list[dict[str, Any]],
    hide_logout: bool = False,
) -> None:
    with st.sidebar:
        st.title("DocChat")
        st.caption("Enterprise Agentic RAG")
        st.divider()

        # Workspace selector
        workspaces = st.session_state.get("workspaces") or []
        if workspaces:
            ws_labels = {w["workspace_id"]: f"{safe_plain_text(w.get('name', 'Workspace'))} ({w.get('role', 'viewer')})" for w in workspaces}
            ws_ids = [w["workspace_id"] for w in workspaces]
            current_ws = st.session_state.get("active_workspace_id")
            idx = ws_ids.index(current_ws) if current_ws in ws_ids else 0
            selected_ws = st.selectbox(
                "Workspace",
                options=ws_ids,
                index=idx,
                format_func=lambda wid: ws_labels.get(wid, wid),
                key="sidebar_ws_select",
            )
            if selected_ws != current_ws:
                chosen = next((w for w in workspaces if w["workspace_id"] == selected_ws), None)
                switch_workspace(
                    st.session_state,
                    workspace_id=selected_ws,
                    role=str(chosen.get("role", "viewer")) if chosen else "viewer",
                )
                st.rerun()

        st.divider()

        # Navigation
        current_page = st.session_state.get("current_page", "dashboard")
        for page_key, label in _NAV_ITEMS:
            btn_type = "primary" if current_page == page_key else "secondary"
            suffix = f" ({documents_count})" if page_key == "documents" else ""
            if st.button(f"{label}{suffix}", use_container_width=True, type=btn_type, key=f"nav_{page_key}"):
                st.session_state["current_page"] = page_key
                st.rerun()

        st.divider()

        # New conversation & history search
        if st.button("+ New Conversation", use_container_width=True, key="sidebar_new_chat"):
            st.session_state["active_conversation_id"] = None
            st.session_state["chat_messages"] = []
            st.session_state["last_response_meta"] = None
            st.session_state["current_page"] = "chat"
            st.rerun()

        search_q = st.text_input("Search conversations", placeholder="Filter by title...", key="sidebar_conv_search")
        filtered_convs = [
            c
            for c in conversations
            if not search_q.strip() or search_q.strip().lower() in str(c.get("title", "")).lower()
        ]
        if filtered_convs:
            st.caption("Recent Conversations")
            for conv in filtered_convs[:8]:
                cid = str(conv.get("conversation_id", ""))
                title = safe_plain_text(conv.get("title", "Untitled"), max_len=34)
                if st.button(title, use_container_width=True, key=f"open_conv_{cid}"):
                    try:
                        detail = chat_api.get_conversation(cid)
                        st.session_state["active_conversation_id"] = cid
                        st.session_state["chat_messages"] = list(detail.get("messages") or [])
                        st.session_state["last_response_meta"] = None
                        st.session_state["current_page"] = "chat"
                        st.rerun()
                    except APIError as exc:
                        st.error(exc.message)
        else:
            st.caption("No conversations yet.")

        st.divider()

        # User profile & logout (never displays tokens!)
        user = st.session_state.get("user") or {}
        st.caption(safe_plain_text(user.get("display_name", "User")))
        st.caption(safe_plain_text(user.get("email", "")))
        st.caption(f"Role: {safe_plain_text(st.session_state.get('active_role', 'viewer')).upper()}")

        if not hide_logout and st.button("Sign out", use_container_width=True, key="sidebar_logout"):
            rt = st.session_state.get("refresh_token")
            if rt:
                with contextlib.suppress(APIError):
                    auth_api.logout(refresh_token=rt)
            clear_auth_session(st.session_state, notice="You have signed out.")
            st.rerun()
