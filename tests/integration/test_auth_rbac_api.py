"""Integration tests for JWT auth lifecycle, refresh rotation/reuse, RBAC, and workspace isolation."""

from __future__ import annotations

import json
from collections.abc import Iterator

from fastapi.testclient import TestClient

from backend.app.agent.graph import AgentWorkflow
from backend.app.core.config import AgentConfig, APIConfig, AuthConfig, RAGConfig
from backend.app.core.rate_limit import InMemoryRateLimiter
from backend.app.dependencies.container import build_default_container
from backend.app.main import create_app
from backend.app.rag.bm25 import BM25Retriever
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.hybrid import HybridRetriever
from backend.app.rag.vector_store import FAISSVectorStore
from tests.conftest import FakeEmbeddingProvider, make_pdf_bytes

JWT_SECRET = "prod-grade-test-signing-key-with-plenty-of-entropy-123456"


class _MockLLM:
    def __init__(self) -> None:
        self.replies: list[str] = []

    @property
    def model_name(self) -> str:
        return "mock-gemini"

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        return self.replies.pop(0)

    def stream(self, *, system_prompt: str, user_prompt: str) -> Iterator[str]:
        yield self.generate(system_prompt=system_prompt, user_prompt=user_prompt)


def _make_auth_app(*, environment: str = "production", auth_rate_limit: int = 50, login_max_attempts: int = 5):
    r_cfg = RAGConfig(enable_ocr_fallback=False, extract_tables=False, enable_reranking=False)
    retriever = HybridRetriever(FAISSVectorStore(FakeEmbeddingProvider()), BM25Retriever(), config=r_cfg)
    llm = _MockLLM()
    workflow = AgentWorkflow(
        retriever=retriever,
        context_builder=ContextBuilder(r_cfg),
        llm=llm,
        config=AgentConfig(),
    )
    container = build_default_container(
        api_config=APIConfig(environment=environment, rate_limit_enabled=True),
        rag_config=r_cfg,
        auth_config=AuthConfig(
            enabled=True,
            jwt_secret_key=JWT_SECRET,
            jwt_issuer="dochat-api",
            jwt_audience="dochat-client",
            access_token_ttl_minutes=15,
            refresh_token_ttl_days=7,
            auth_rate_limit_requests=auth_rate_limit,
            auth_rate_limit_window_seconds=60,
            login_max_failed_attempts=login_max_attempts,
            login_lockout_seconds=120,
        ),
        rate_limiter=InMemoryRateLimiter(max_requests=200, window_seconds=60),
        workflow_and_retriever=(workflow, retriever),
    )
    return TestClient(create_app(container)), llm, container


def _bearer(token: str, workspace_id: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {token}"}
    if workspace_id:
        headers["X-Workspace-Id"] = workspace_id
    return headers


def test_register_login_refresh_rotation_reuse_detection_and_logout() -> None:
    client, _, container = _make_auth_app()

    # Unauthenticated request fails closed with 401.
    assert client.get("/api/v1/documents").status_code == 401
    assert client.get("/api/v1/auth/me").status_code == 401

    # Register Alice
    reg = client.post(
        "/api/v1/auth/register",
        json={
            "email": "Alice@Example.com",
            "password": "Str0ng!Password#99",
            "display_name": "Alice",
            "workspace_name": "Alice KB",
        },
    )
    assert reg.status_code == 201
    alice_data = reg.json()
    alice_access = alice_data["access_token"]
    rt_1 = alice_data["refresh_token"]
    assert alice_data["user"]["email"] == "alice@example.com"
    assert alice_data["user"]["active_role"] == "owner"

    # Duplicate registration returns 409 without exposing stored password hash.
    dup = client.post(
        "/api/v1/auth/register",
        json={
            "email": "alice@example.com",
            "password": "Another!Password#88",
            "display_name": "Alice Two",
        },
    )
    assert dup.status_code == 409
    assert dup.json()["error_code"] == "REGISTRATION_CONFLICT"

    # Profile endpoint works with valid Bearer token.
    me = client.get("/api/v1/auth/me", headers=_bearer(alice_access))
    assert me.status_code == 200
    assert me.json()["email"] == "alice@example.com"

    # Unknown account and wrong password produce IDENTICAL sanitized 401 message.
    bad_pw = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "Wrong!Password#11"},
    )
    unknown = client.post(
        "/api/v1/auth/login",
        json={"email": "nobody@example.com", "password": "Wrong!Password#11"},
    )
    assert bad_pw.status_code == 401
    assert unknown.status_code == 401
    assert bad_pw.json()["message"] == unknown.json()["message"]

    # Refresh token rotation issues rt_2 and marks rt_1 rotated.
    rot = client.post("/api/v1/auth/refresh", json={"refresh_token": rt_1})
    assert rot.status_code == 200
    rt_2 = rot.json()["refresh_token"]
    assert rt_2 != rt_1

    # REUSE DETECTION: replaying rt_1 fails AND revokes the entire token family (including rt_2)!
    replay = client.post("/api/v1/auth/refresh", json={"refresh_token": rt_1})
    assert replay.status_code == 401
    assert replay.json()["error_code"] == "REFRESH_TOKEN_REUSED"
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": rt_2}).status_code == 401

    # Fresh login + logout revokes new refresh token immediately.
    login = client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "Str0ng!Password#99"},
    )
    assert login.status_code == 200
    rt_3 = login.json()["refresh_token"]
    out = client.post("/api/v1/auth/logout", json={"refresh_token": rt_3})
    assert out.status_code == 200
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": rt_3}).status_code == 401
    assert container.auth_mode == "jwt_rbac"


def test_rbac_roles_cross_workspace_isolation_and_immediate_revocation() -> None:
    client, llm, _ = _make_auth_app()

    # Register Owner (Alice), Bob (will become admin/member/viewer), Eve (outsider).
    alice = client.post(
        "/api/v1/auth/register",
        json={"email": "alice@acme.io", "password": "Str0ng!Password#1", "display_name": "Alice", "workspace_name": "Acme"},
    ).json()
    bob = client.post(
        "/api/v1/auth/register",
        json={"email": "bob@acme.io", "password": "Str0ng!Password#2", "display_name": "Bob", "workspace_name": "BobWS"},
    ).json()
    eve = client.post(
        "/api/v1/auth/register",
        json={"email": "eve@other.io", "password": "Str0ng!Password#3", "display_name": "Eve", "workspace_name": "EveWS"},
    ).json()

    ws_acme = alice["user"]["active_workspace_id"]
    alice_tok = alice["access_token"]
    bob_tok = bob["access_token"]
    eve_tok = eve["access_token"]
    bob_id = bob["user"]["user_id"]

    # Owner uploads PDF into Acme workspace.
    pdf = make_pdf_bytes(["Quarterly revenue reached 145 million with strong security posture."])
    up = client.post(
        "/api/v1/documents/upload",
        headers=_bearer(alice_tok, ws_acme),
        files={"file": ("acme_q2.pdf", pdf, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["document"]["document_id"]

    # Eve tries spoofing X-Workspace-Id: ws_acme -> 403 Forbidden!
    assert client.get("/api/v1/documents", headers=_bearer(eve_tok, ws_acme)).status_code == 403
    assert client.get(f"/api/v1/workspaces/{ws_acme}/members", headers=_bearer(eve_tok)).status_code == 403

    # Alice adds Bob as VIEWER.
    add = client.post(
        f"/api/v1/workspaces/{ws_acme}/members",
        headers=_bearer(alice_tok),
        json={"email": "bob@acme.io", "role": "viewer"},
    )
    assert add.status_code == 201

    # VIEWER can read docs & conversations, CANNOT upload, chat, delete, or list members.
    assert client.get("/api/v1/documents", headers=_bearer(bob_tok, ws_acme)).status_code == 200
    assert client.get("/api/v1/conversations", headers=_bearer(bob_tok, ws_acme)).status_code == 200
    assert (
        client.post(
            "/api/v1/documents/upload",
            headers=_bearer(bob_tok, ws_acme),
            files={"file": ("no.pdf", pdf, "application/pdf")},
        ).status_code
        == 403
    )
    assert client.post("/api/v1/chat", headers=_bearer(bob_tok, ws_acme), json={"question": "Q?"}).status_code == 403
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=_bearer(bob_tok, ws_acme)).status_code == 403
    assert client.get(f"/api/v1/workspaces/{ws_acme}/members", headers=_bearer(bob_tok)).status_code == 403

    # Alice promotes Bob to MEMBER -> immediately takes effect without re-login!
    prom = client.patch(
        f"/api/v1/workspaces/{ws_acme}/members/{bob_id}",
        headers=_bearer(alice_tok),
        json={"role": "member"},
    )
    assert prom.status_code == 200
    llm.replies.extend(
        [
            json.dumps({"intent": "qa", "standalone_query": "quarterly revenue"}),
            json.dumps({"is_sufficient": True, "relevant_chunk_ids": [f"{doc_id}:p1:c0"], "rationale": "ok"}),
            "Revenue reached 145 million [acme_q2.pdf, p. 1].",
            json.dumps({"is_grounded": True, "unsupported_claims": []}),
        ]
    )
    assert client.post("/api/v1/chat", headers=_bearer(bob_tok, ws_acme), json={"question": "Revenue?"}).status_code == 200
    # MEMBER still cannot delete documents.
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=_bearer(bob_tok, ws_acme)).status_code == 403

    # Alice promotes Bob to ADMIN -> cannot promote self to OWNER or demote Alice!
    assert (
        client.patch(
            f"/api/v1/workspaces/{ws_acme}/members/{bob_id}",
            headers=_bearer(alice_tok),
            json={"role": "admin"},
        ).status_code
        == 200
    )
    assert (
        client.patch(
            f"/api/v1/workspaces/{ws_acme}/members/{alice['user']['user_id']}",
            headers=_bearer(bob_tok),
            json={"role": "viewer"},
        ).status_code
        == 403
    )
    assert (
        client.patch(
            f"/api/v1/workspaces/{ws_acme}/members/{bob_id}",
            headers=_bearer(bob_tok),
            json={"role": "owner"},
        ).status_code
        == 403
    )
    # ADMIN CAN delete documents and list members.
    assert client.get(f"/api/v1/workspaces/{ws_acme}/members", headers=_bearer(bob_tok)).status_code == 200
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=_bearer(bob_tok, ws_acme)).status_code == 200

    # Last owner cannot be removed.
    assert (
        client.delete(
            f"/api/v1/workspaces/{ws_acme}/members/{alice['user']['user_id']}",
            headers=_bearer(alice_tok),
        ).status_code
        == 409
    )

    # Removing Bob IMMEDIATELY revokes access to Acme workspace using his still-unexpired JWT!
    assert client.delete(f"/api/v1/workspaces/{ws_acme}/members/{bob_id}", headers=_bearer(alice_tok)).status_code == 200
    assert client.get("/api/v1/documents", headers=_bearer(bob_tok, ws_acme)).status_code == 403


def test_login_brute_force_lockout_and_auth_rate_limit() -> None:
    client, _, _ = _make_auth_app(auth_rate_limit=20, login_max_attempts=3)
    client.post(
        "/api/v1/auth/register",
        json={"email": "victim@acme.io", "password": "Str0ng!Password#1", "display_name": "Victim"},
    )
    for _ in range(3):
        res = client.post(
            "/api/v1/auth/login",
            json={"email": "victim@acme.io", "password": "Wrong!Password#1"},
        )
        assert res.status_code == 401

    locked = client.post(
        "/api/v1/auth/login",
        json={"email": "victim@acme.io", "password": "Str0ng!Password#1"},
    )
    assert locked.status_code == 429
    assert "Retry-After" in locked.headers
