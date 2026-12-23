"""Unit & integration tests for Stage 7 Streamlit frontend API client, SSE, session, and XSS safety."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from frontend.api.auth import AuthAPI
from frontend.api.chat import ChatAPI
from frontend.api.client import APIClient, APIError, parse_sse_lines
from frontend.api.documents import DocumentsAPI
from frontend.api.workspaces import WorkspacesAPI
from frontend.components.citation_panel import build_citation_summary
from frontend.utils.formatting import (
    escape_html_text,
    format_bytes,
    sanitize_display_filename,
    validate_upload_file,
)
from frontend.utils.session import (
    can_do,
    clear_auth_session,
    init_session,
    is_authenticated,
    store_token_pair,
    switch_workspace,
)


def _mock_client(handler, state: dict | None = None, *, expired_flag: list[bool] | None = None) -> APIClient:
    session = state if state is not None else {}
    init_session(session)
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return APIClient(
        base_url="http://test-api:8000",
        get_access_token=lambda: session.get("access_token"),
        get_refresh_token=lambda: session.get("refresh_token"),
        get_workspace_id=lambda: session.get("active_workspace_id"),
        on_tokens_refreshed=lambda p: store_token_pair(session, p),
        on_session_expired=lambda: (
            expired_flag.append(True) if expired_flag is not None else None,
            clear_auth_session(session, notice="expired"),
        ),
        http_client=http,
    )


def test_api_client_auth_headers_and_single_shot_refresh_rotation() -> None:
    session: dict = {}
    init_session(session)
    store_token_pair(
        session,
        {
            "access_token": "old_access",
            "refresh_token": "old_refresh",
            "user": {"user_id": "u1", "active_workspace_id": "ws_1", "active_role": "member"},
        },
    )
    calls: list[tuple[str, str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth_hdr = request.headers.get("Authorization", "")
        calls.append((request.method, request.url.path, auth_hdr))
        if request.url.path == "/api/v1/documents" and auth_hdr == "Bearer old_access":
            return httpx.Response(401, json={"error_code": "TOKEN_EXPIRED", "message": "Expired"})
        if request.url.path == "/api/v1/auth/refresh":
            body = json.loads(request.content.decode())
            assert body["refresh_token"] == "old_refresh"
            return httpx.Response(
                200,
                json={
                    "access_token": "new_access",
                    "refresh_token": "new_refresh",
                    "user": {"user_id": "u1", "active_workspace_id": "ws_1", "active_role": "admin"},
                },
            )
        if request.url.path == "/api/v1/documents" and auth_hdr == "Bearer new_access":
            assert request.headers.get("X-Workspace-Id") == "ws_1"
            return httpx.Response(200, json={"documents": [{"document_id": "d1"}], "total": 1})
        return httpx.Response(500)

    api = DocumentsAPI(_mock_client(handler, session))
    result = api.list_documents()
    assert result["total"] == 1
    assert session["access_token"] == "new_access"
    assert session["refresh_token"] == "new_refresh"
    assert session["active_role"] == "admin"
    assert len(calls) == 3


def test_expired_refresh_clears_session_and_does_not_loop() -> None:
    session: dict = {}
    init_session(session)
    store_token_pair(
        session,
        {
            "access_token": "expired_access",
            "refresh_token": "revoked_refresh",
            "user": {"user_id": "u1", "active_workspace_id": "ws_1", "active_role": "member"},
        },
    )
    expired_flag: list[bool] = []
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(401, json={"error_code": "TOKEN_EXPIRED", "message": "Expired"})

    api = DocumentsAPI(_mock_client(handler, session, expired_flag=expired_flag))
    with pytest.raises(APIError) as exc_info:
        api.list_documents()
    assert exc_info.value.status_code == 401
    assert expired_flag == [True]
    assert is_authenticated(session) is False
    # 1 initial call + 1 refresh attempt (NO infinite loop)
    assert attempts == 2


def test_auth_workspaces_documents_and_chat_api_wrappers() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/v1/auth/register":
            return httpx.Response(201, json={"access_token": "a", "refresh_token": "r", "user": {"user_id": "u1"}})
        if path == "/api/v1/auth/login":
            return httpx.Response(200, json={"access_token": "a", "refresh_token": "r", "user": {"user_id": "u1"}})
        if path == "/api/v1/auth/logout":
            return httpx.Response(200, json={"logged_out": True})
        if path == "/api/v1/workspaces":
            return httpx.Response(200, json={"workspaces": [{"workspace_id": "ws1"}], "total": 1})
        if path == "/api/v1/documents/upload":
            return httpx.Response(201, json={"document": {"document_id": "d1"}, "deduplicated": False})
        if path == "/api/v1/documents/d1" and request.method == "DELETE":
            return httpx.Response(200, json={"deleted": True, "resource_id": "d1"})
        if path == "/api/v1/chat":
            return httpx.Response(200, json={"answer": "OK", "citations": [], "conversation_id": "c1"})
        if path == "/api/v1/chat/compare":
            return httpx.Response(200, json={"answer": "Diff", "intent": "compare", "citations": []})
        if path == "/api/v1/chat/summarize":
            return httpx.Response(200, json={"answer": "Sum", "intent": "summarize", "citations": []})
        return httpx.Response(404, json={"error_code": "NOT_FOUND", "message": "Missing"})

    client = _mock_client(handler)
    assert AuthAPI(client).register(email="a@b.com", password="p", display_name="A")["access_token"] == "a"
    assert AuthAPI(client).login(email="a@b.com", password="p")["access_token"] == "a"
    assert AuthAPI(client).logout(refresh_token="r")["logged_out"] is True
    assert WorkspacesAPI(client).list_workspaces()["total"] == 1
    assert DocumentsAPI(client).upload(filename="t.pdf", data=b"%PDF-1.7")["deduplicated"] is False
    assert DocumentsAPI(client).delete_document("d1")["deleted"] is True
    assert ChatAPI(client).ask(question="Q?")["answer"] == "OK"
    assert ChatAPI(client).compare(document_ids=["d1", "d2"], aspect="risks")["intent"] == "compare"
    assert ChatAPI(client).summarize(document_ids=None, focus="all")["intent"] == "summarize"


def test_sse_parser_handles_full_sequence_malformed_and_trailing_frame() -> None:
    lines = iter(
        [
            ": heartbeat comment",
            "event: progress",
            'data: {"node": "retrieve"}',
            "",
            "event: citations",
            'data: {"citations": [{"source_filename": "a.pdf", "page_number": 2}]}',
            "",
            "event: error",
            "data: {not-valid-json",
            "",
            "event: answer",
            'data: {"answer": "Verified [a.pdf, p. 2]."}',
            "",
            "event: done",
            'data: {"status": "completed"}',
        ]
    )
    events = list(parse_sse_lines(lines))
    assert [e.event for e in events] == ["progress", "citations", "error", "answer", "done"]
    assert events[0].data["node"] == "retrieve"
    assert events[1].data["citations"][0]["page_number"] == 2
    assert events[2].data["malformed"] is True
    assert events[3].data["answer"] == "Verified [a.pdf, p. 2]."
    assert events[4].data["status"] == "completed"


def test_upload_validation_and_formatters() -> None:
    assert validate_upload_file(b"%PDF-1.7 body", "valid.pdf", max_upload_mb=5) is None
    assert "PDF files" in (validate_upload_file(b"%PDF-1.7", "notes.txt") or "")
    assert "empty" in (validate_upload_file(b"", "empty.pdf") or "")
    assert "limit" in (validate_upload_file(b"%PDF-" + b"a" * (2 * 1024 * 1024), "big.pdf", max_upload_mb=1) or "")
    assert "header" in (validate_upload_file(b"<html>fake</html>", "fake.pdf") or "")
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KB"
    assert format_bytes(2 * 1024 * 1024) == "2.00 MB"


def test_workspace_switch_clears_scoped_state_and_rbac_ui_hints() -> None:
    session: dict = {}
    init_session(session)
    session["active_workspace_id"] = "ws_a"
    session["active_role"] = "viewer"
    session["active_conversation_id"] = "conv_a"
    session["chat_messages"] = [{"role": "user", "content": "secret A"}]
    session["last_response_meta"] = {"answer": "secret A"}

    assert can_do(session, "doc:read") is True
    assert can_do(session, "doc:write") is False
    assert can_do(session, "chat:query") is False
    assert can_do(session, "doc:delete") is False

    switch_workspace(session, workspace_id="ws_b", role="admin")
    assert session["active_workspace_id"] == "ws_b"
    assert session["active_role"] == "admin"
    assert session["active_conversation_id"] is None
    assert session["chat_messages"] == []
    assert session["last_response_meta"] is None
    assert can_do(session, "doc:delete") is True
    assert can_do(session, "member:manage") is True


def test_citation_summary_builder_distinguishes_verified_invalid_and_unsupported() -> None:
    meta = {
        "citations": [{"source_filename": "q2.pdf", "page_number": 3, "chunk_id": "d1:p3:c0", "content_type": "text"}],
        "grounding": {"is_grounded": False, "unsupported_claims": ["Claim X lacks support"]},
        "citation_validation": {"is_valid": False, "invalid_citations": ["[fake.pdf, p. 99]"], "missing_citations": False},
        "used_fallback": True,
        "fallback_reason": "grounding_validation_failed",
        "retrieval_retries": 1,
        "generation_retries": 1,
        "trace": [{"node": "retrieve", "status": "ok", "latency_ms": 14.2, "details": {"hit_count": 3}}],
    }
    summary = build_citation_summary(meta)
    assert len(summary["verified_citations"]) == 1
    assert summary["invalid_citations"] == ["[fake.pdf, p. 99]"]
    assert summary["unsupported_claims"] == ["Claim X lacks support"]
    assert summary["used_fallback"] is True
    assert summary["retrieval_retries"] == 1


def test_xss_payload_escaping_and_no_dynamic_unsafe_html_in_frontend() -> None:
    xss = '<script>alert("xss")</script><img src=x onerror=alert(1)>'
    escaped = escape_html_text(xss)
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped
    assert sanitize_display_filename("../../evil/<script>.pdf") == "<script>.pdf"

    # Static audit: only the single trusted static theme loader in frontend/app.py may pass unsafe_allow_html.
    frontend_root = Path(__file__).resolve().parents[2] / "frontend"
    hits: list[str] = []
    for py_file in sorted(frontend_root.rglob("*.py")):
        content = py_file.read_text(encoding="utf-8")
        if "unsafe_allow_html" in content:
            hits.append(str(py_file.relative_to(frontend_root)))
    assert hits == ["app.py"]


def test_streamlit_app_renders_login_and_switches_to_register() -> None:
    """Real headless Streamlit AppTest verifying frontend/app.py loads with zero runtime exceptions."""
    from streamlit.testing.v1 import AppTest

    app_path = str(Path(__file__).resolve().parents[2] / "frontend" / "app.py")
    at = AppTest.from_file(app_path).run(timeout=15)
    assert not at.exception
    assert any("DocChat" in t.value for t in at.title)
    assert any("Sign in" in s.value for s in at.subheader)

    # Toggle to registration screen.
    reg_btn = next(b for b in at.button if "Create one" in b.label)
    reg_btn.click().run(timeout=15)
    assert not at.exception
    assert any("Register" in s.value for s in at.subheader)
