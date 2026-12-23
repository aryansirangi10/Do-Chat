"""Workspace creation and RBAC-gated member management view."""

from __future__ import annotations

import streamlit as st

from frontend.api.client import APIError
from frontend.api.workspaces import WorkspacesAPI
from frontend.components.status_indicator import render_error_banner
from frontend.utils.formatting import safe_plain_text
from frontend.utils.session import can_do, switch_workspace

_ROLES = ["viewer", "member", "admin", "owner"]


def render_workspace_view(workspaces_api: WorkspacesAPI) -> None:
    st.header("Workspaces & Team")

    active_ws = st.session_state.get("active_workspace_id")
    active_role = str(st.session_state.get("active_role") or "viewer")
    st.caption(f"Active workspace ID: {safe_plain_text(active_ws)} · Your role: {active_role.upper()}")

    with st.expander("Create a new workspace", expanded=False):
        with st.form("create_ws_form", clear_on_submit=True):
            ws_name = st.text_input("Workspace name", placeholder="Research Team KB")
            create_btn = st.form_submit_button("Create workspace", type="primary")
        if create_btn:
            if len(ws_name.strip()) < 2:
                st.warning("Workspace name must be at least 2 characters.")
            else:
                try:
                    created = workspaces_api.create_workspace(name=ws_name)
                    refreshed = workspaces_api.list_workspaces()
                    st.session_state["workspaces"] = list(refreshed.get("workspaces") or [])
                    switch_workspace(
                        st.session_state,
                        workspace_id=str(created["workspace_id"]),
                        role=str(created.get("role", "owner")),
                    )
                    st.success(f"Created workspace '{safe_plain_text(created.get('name'))}'.")
                    st.rerun()
                except APIError as exc:
                    render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)

    st.divider()
    st.subheader("Workspace Members")

    if not active_ws:
        st.info("Select a workspace first.")
        return

    if not can_do(st.session_state, "member:list"):
        st.info("Listing and managing workspace members requires `owner` or `admin` role.")
        return

    try:
        member_resp = workspaces_api.list_members(workspace_id=active_ws)
        members = list(member_resp.get("members") or [])
    except APIError as exc:
        render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)
        return

    for member in members:
        uid = str(member.get("user_id", ""))
        email = safe_plain_text(member.get("email", ""))
        dname = safe_plain_text(member.get("display_name", ""))
        cur_role = str(member.get("role", "viewer"))
        with st.container(border=True):
            cols = st.columns([3, 2, 1])
            with cols[0]:
                st.text(f"{dname} ({email})")
            with cols[1]:
                new_role = st.selectbox(
                    "Role",
                    options=_ROLES,
                    index=_ROLES.index(cur_role) if cur_role in _ROLES else 0,
                    key=f"role_{uid}",
                    label_visibility="collapsed",
                )
                if new_role != cur_role and st.button("Update", key=f"upd_role_{uid}"):
                    try:
                        workspaces_api.update_member_role(
                            workspace_id=active_ws,
                            user_id=uid,
                            role=new_role,
                        )
                        st.success("Role updated.")
                        st.rerun()
                    except APIError as exc:
                        render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)
            with cols[2]:
                if st.button("Remove", key=f"rm_mem_{uid}"):
                    try:
                        workspaces_api.remove_member(workspace_id=active_ws, user_id=uid)
                        st.success("Member removed.")
                        st.rerun()
                    except APIError as exc:
                        render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)

    st.subheader("Add Existing User")
    with st.form("add_member_form", clear_on_submit=True):
        c1, c2 = st.columns([2, 1])
        with c1:
            invite_email = st.text_input("Registered user email", placeholder="colleague@company.com")
        with c2:
            allowed_roles = _ROLES if active_role in ("owner", "dev_admin") else ["viewer", "member", "admin"]
            invite_role = st.selectbox("Role", options=allowed_roles, index=1)
        added = st.form_submit_button("Add member", type="primary")
    if added and invite_email.strip():
        try:
            workspaces_api.add_member(workspace_id=active_ws, email=invite_email, role=invite_role)
            st.success("Member added to workspace.")
            st.rerun()
        except APIError as exc:
            render_error_banner(exc.message, error_code=exc.error_code, request_id=exc.request_id)
