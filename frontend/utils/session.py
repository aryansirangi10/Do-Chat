"""Streamlit session-state management (tokens never logged or displayed in UI).

Security limitation note:
Streamlit stores ``st.session_state`` in server-side Python memory tied to the active
WebSocket session. It is NOT equivalent to hardened HttpOnly/Secure/SameSite browser
cookies with CSRF double-submit protection. Use a cookie-backed BFF/reverse proxy
for high-assurance multi-user browser deployments.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

# UX-only mirror of backend RBAC matrix. Authoritative authorization ALWAYS lives in FastAPI.
ROLE_CAPABILITIES: dict[str, frozenset[str]] = {
    "owner": frozenset({"doc:read", "doc:write", "doc:delete", "chat:query", "member:list", "member:manage"}),
    "admin": frozenset({"doc:read", "doc:write", "doc:delete", "chat:query", "member:list", "member:manage"}),
    "member": frozenset({"doc:read", "doc:write", "chat:query"}),
    "viewer": frozenset({"doc:read"}),
    "dev_admin": frozenset({"doc:read", "doc:write", "doc:delete", "chat:query", "member:list", "member:manage"}),
}

SESSION_DEFAULTS: dict[str, Any] = {
    "access_token": None,
    "refresh_token": None,
    "user": None,
    "active_workspace_id": None,
    "active_role": "viewer",
    "workspaces": [],
    "current_page": "dashboard",
    "auth_mode": "login",
    "active_conversation_id": None,
    "chat_messages": [],
    "last_response_meta": None,
    "pending_delete_doc_id": None,
    "pending_delete_conv_id": None,
    "session_notice": None,
    "theme_mode": "light",
}


def init_session(state: MutableMapping[str, Any]) -> None:
    """Populate missing session keys cleanly without overwriting active values."""
    for key, default in SESSION_DEFAULTS.items():
        if key not in state:
            state[key] = list(default) if isinstance(default, list) else default


def is_authenticated(state: MutableMapping[str, Any]) -> bool:
    return bool(state.get("access_token") and state.get("user"))


def store_token_pair(state: MutableMapping[str, Any], payload: dict[str, Any]) -> None:
    """Save tokens and server-verified user metadata into session state (never prints/logs)."""
    user = payload.get("user") or {}
    state["access_token"] = payload.get("access_token")
    state["refresh_token"] = payload.get("refresh_token")
    state["user"] = user
    if user.get("active_workspace_id"):
        state["active_workspace_id"] = user["active_workspace_id"]
    if user.get("active_role"):
        state["active_role"] = user["active_role"]


def clear_auth_session(state: MutableMapping[str, Any], *, notice: str | None = None) -> None:
    """Wipe tokens, user data, and workspace-scoped chat state on logout or expiry."""
    state["access_token"] = None
    state["refresh_token"] = None
    state["user"] = None
    state["active_workspace_id"] = None
    state["active_role"] = "viewer"
    state["workspaces"] = []
    state["active_conversation_id"] = None
    state["chat_messages"] = []
    state["last_response_meta"] = None
    state["pending_delete_doc_id"] = None
    state["pending_delete_conv_id"] = None
    state["current_page"] = "dashboard"
    state["auth_mode"] = "login"
    if notice:
        state["session_notice"] = notice


def switch_workspace(state: MutableMapping[str, Any], *, workspace_id: str, role: str) -> None:
    """Switch active workspace context and reset workspace-scoped UI state to prevent leaks."""
    if state.get("active_workspace_id") == workspace_id:
        state["active_role"] = role
        return
    state["active_workspace_id"] = workspace_id
    state["active_role"] = role
    state["active_conversation_id"] = None
    state["chat_messages"] = []
    state["last_response_meta"] = None
    state["pending_delete_doc_id"] = None
    state["pending_delete_conv_id"] = None


def can_do(state: MutableMapping[str, Any], capability: str) -> bool:
    """UI visibility hint only — backend enforces actual RBAC on every request."""
    role = str(state.get("active_role") or "viewer")
    return capability in ROLE_CAPABILITIES.get(role, frozenset())
