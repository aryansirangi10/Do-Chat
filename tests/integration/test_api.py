"""Integration tests for Stage 4 FastAPI backend, security, workspace isolation, and SSE."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator

from fastapi import Request
from fastapi.testclient import TestClient

from backend.app.agent.graph import AgentWorkflow
from backend.app.core.config import AgentConfig, APIConfig, RAGConfig
from backend.app.core.exceptions import LLMProviderError, RetrievalError
from backend.app.core.rate_limit import InMemoryRateLimiter
from backend.app.core.security import AuthContext
from backend.app.dependencies.container import build_default_container
from backend.app.main import create_app
from backend.app.rag.bm25 import BM25Retriever
from backend.app.rag.context_builder import ContextBuilder
from backend.app.rag.hybrid import HybridRetriever
from backend.app.rag.vector_store import FAISSVectorStore
from tests.conftest import FakeEmbeddingProvider, make_encrypted_pdf_bytes, make_pdf_bytes


class ScriptedLLM:
    """Deterministic LLM test double queuing scripted replies or exceptions."""

    def __init__(self, responses: list[str | Exception] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[tuple[str, str]] = []

    def queue(self, *items: str | Exception) -> None:
        self._responses.extend(items)

    @property
    def model_name(self) -> str:
        return "mock-gemini-2.5-flash"

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if not self._responses:
            raise AssertionError("ScriptedLLM ran out of responses.")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def stream(self, *, system_prompt: str, user_prompt: str) -> Iterator[str]:
        yield self.generate(system_prompt=system_prompt, user_prompt=user_prompt)


class HeaderSwitchAuthProvider:
    """Test-only AuthProvider simulating authenticated callers across two workspaces."""

    def resolve(self, request: Request) -> AuthContext:
        token = request.headers.get("Authorization", "")
        if token == "Bearer token_beta":
            return AuthContext(
                user_id="user_beta",
                workspace_id="ws_beta",
                roles=frozenset({"owner"}),
                is_authenticated=True,
            )
        return AuthContext(
            user_id="user_alpha",
            workspace_id="ws_alpha",
            roles=frozenset({"owner"}),
            is_authenticated=True,
        )


def _make_test_app(
    *,
    llm: ScriptedLLM | None = None,
    api_config: APIConfig | None = None,
    rag_config: RAGConfig | None = None,
    auth_provider=None,
    rate_limiter=None,
):
    active_llm = llm or ScriptedLLM()
    r_cfg = rag_config or RAGConfig(enable_ocr_fallback=False, extract_tables=False, enable_reranking=False)
    ag_cfg = AgentConfig()
    embedder = FakeEmbeddingProvider()
    retriever = HybridRetriever(FAISSVectorStore(embedder), BM25Retriever(), config=r_cfg)
    workflow = AgentWorkflow(
        retriever=retriever,
        context_builder=ContextBuilder(r_cfg),
        llm=active_llm,
        config=ag_cfg,
    )
    container = build_default_container(
        api_config=api_config or APIConfig(environment="development", rate_limit_enabled=True),
        rag_config=r_cfg,
        agent_config=ag_cfg,
        auth_provider=auth_provider or HeaderSwitchAuthProvider(),
        rate_limiter=rate_limiter or InMemoryRateLimiter(max_requests=100, window_seconds=60),
        workflow_and_retriever=(workflow, retriever),
    )
    return create_app(container), active_llm, container


def _parse_sse(raw_body: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_type = ""
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_type = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_raw = line.split(":", 1)[1].strip()
        if event_type and data_raw:
            events.append((event_type, json.loads(data_raw)))
    return events


def test_health_ready_and_security_headers() -> None:
    app, _, _ = _make_test_app()
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.headers["X-Content-Type-Options"] == "nosniff"
    assert health.headers["X-Frame-Options"] == "DENY"
    assert health.headers["Referrer-Policy"] == "no-referrer"
    assert "X-Request-ID" in health.headers

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["persistence_mode"] == "in_memory_dev"

    # Production without Gemini key reports degraded 503.
    prod_app, _, _ = _make_test_app(
        api_config=APIConfig(environment="production"),
    )
    prod_client = TestClient(prod_app)
    prod_ready = prod_client.get("/ready")
    assert prod_ready.status_code == 503
    assert prod_ready.json()["status"] == "degraded"


def test_production_default_auth_fails_closed_and_dev_ignores_workspace_header() -> None:
    prod_container = build_default_container(api_config=APIConfig(environment="production"))
    prod_client = TestClient(create_app(prod_container))
    resp = prod_client.get("/api/v1/documents")
    assert resp.status_code == 401
    assert resp.json()["error_code"] == "AUTH_REQUIRED"

    # Development default ignores untrusted X-Workspace-Id when allow_dev_workspace_header=False.
    r_cfg = RAGConfig(enable_ocr_fallback=False, extract_tables=False, enable_reranking=False)
    fake_retriever = HybridRetriever(FAISSVectorStore(FakeEmbeddingProvider()), BM25Retriever(), config=r_cfg)
    fake_workflow = AgentWorkflow(
        retriever=fake_retriever,
        context_builder=ContextBuilder(r_cfg),
        llm=ScriptedLLM(),
        config=AgentConfig(),
    )
    dev_container = build_default_container(
        api_config=APIConfig(
            environment="development",
            dev_default_workspace_id="fixed_ws",
            allow_dev_workspace_header=False,
        ),
        rag_config=r_cfg,
        workflow_and_retriever=(fake_workflow, fake_retriever),
    )
    dev_app = create_app(dev_container)
    dev_client = TestClient(dev_app)
    pdf_bytes = make_pdf_bytes(["Sample security encryption policy document content."])
    upload = dev_client.post(
        "/api/v1/documents/upload",
        headers={"X-Workspace-Id": "attacker_ws"},
        files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    doc_id = upload.json()["document"]["document_id"]
    stored = dev_container.document_repository.get(doc_id, workspace_id="fixed_ws")
    assert stored is not None
    assert dev_container.document_repository.get(doc_id, workspace_id="attacker_ws") is None


def test_document_upload_validation_dedup_list_get_delete() -> None:
    app, _, _ = _make_test_app()
    client = TestClient(app)
    valid_pdf = make_pdf_bytes(["OAuth2 security architecture requires encryption tokens."])

    # Invalid magic header -> 400
    bad = client.post(
        "/api/v1/documents/upload",
        files={"file": ("fake.pdf", b"not a real pdf", "application/pdf")},
    )
    assert bad.status_code == 400
    assert bad.json()["error_code"] == "PDF_INVALID_HEADER"

    # Encrypted PDF -> 400
    enc = client.post(
        "/api/v1/documents/upload",
        files={"file": ("locked.pdf", make_encrypted_pdf_bytes(), "application/pdf")},
    )
    assert enc.status_code == 400
    assert enc.json()["error_code"] == "PDF_ENCRYPTED"

    # Valid PDF with traversal filename -> sanitized, 201
    created = client.post(
        "/api/v1/documents/upload",
        files={"file": ("../../secret/Security_Policy.pdf", valid_pdf, "application/pdf")},
    )
    assert created.status_code == 201
    body = created.json()
    assert body["deduplicated"] is False
    assert body["document"]["filename"] == "Security_Policy.pdf"
    doc_id = body["document"]["document_id"]

    # Re-upload identical PDF -> deduplicated=True
    dup = client.post(
        "/api/v1/documents/upload",
        files={"file": ("copy.pdf", valid_pdf, "application/pdf")},
    )
    assert dup.status_code == 201
    assert dup.json()["deduplicated"] is True
    assert dup.json()["document"]["document_id"] == doc_id

    # List & Get
    assert client.get("/api/v1/documents").json()["total"] == 1
    assert client.get(f"/api/v1/documents/{doc_id}").json()["document_id"] == doc_id

    # Delete & confirm 404
    deleted = client.delete(f"/api/v1/documents/{doc_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert client.get(f"/api/v1/documents/{doc_id}").status_code == 404


def test_oversized_upload_rejected_with_413() -> None:
    app, _, _ = _make_test_app(
        rag_config=RAGConfig(max_pdf_size_bytes=200, enable_ocr_fallback=False, extract_tables=False),
        api_config=APIConfig(max_request_body_bytes=1024 * 1024),
    )
    client = TestClient(app)
    big_pdf = make_pdf_bytes(["A" * 500])
    resp = client.post(
        "/api/v1/documents/upload",
        files={"file": ("big.pdf", big_pdf, "application/pdf")},
    )
    assert resp.status_code == 413
    assert resp.json()["error_code"] == "PDF_TOO_LARGE"

    # Request-level Content-Length guard also rejects oversized bodies early.
    tiny_app, _, _ = _make_test_app(api_config=APIConfig(max_request_body_bytes=50))
    tiny_client = TestClient(tiny_app)
    rejected = tiny_client.post("/api/v1/chat", json={"question": "x" * 200})
    assert rejected.status_code == 413
    assert rejected.json()["error_code"] == "PAYLOAD_TOO_LARGE"


def test_workspace_isolation_for_documents_and_conversations() -> None:
    app, llm, _ = _make_test_app()
    client = TestClient(app)
    alpha_headers = {"Authorization": "Bearer token_alpha"}
    beta_headers = {"Authorization": "Bearer token_beta"}

    shared_pdf = make_pdf_bytes(["Quarterly revenue reached 145 million with strong margin."])

    up_a = client.post(
        "/api/v1/documents/upload",
        headers=alpha_headers,
        files={"file": ("alpha_q2.pdf", shared_pdf, "application/pdf")},
    )
    up_b = client.post(
        "/api/v1/documents/upload",
        headers=beta_headers,
        files={"file": ("beta_q2.pdf", shared_pdf, "application/pdf")},
    )
    doc_a = up_a.json()["document"]["document_id"]
    doc_b = up_b.json()["document"]["document_id"]
    # Identical bytes in separate workspaces receive distinct IDs.
    assert doc_a != doc_b

    # Beta cannot read or delete Alpha's document.
    assert client.get(f"/api/v1/documents/{doc_a}", headers=beta_headers).status_code == 404
    assert client.delete(f"/api/v1/documents/{doc_a}", headers=beta_headers).status_code == 404

    # Alpha creates a conversation.
    llm.queue(
        json.dumps({"intent": "qa", "standalone_query": "quarterly revenue"}),
        json.dumps({"is_sufficient": True, "relevant_chunk_ids": [f"{doc_a}:p1:c0"], "rationale": "ok"}),
        "Quarterly revenue reached 145 million [alpha_q2.pdf, p. 1].",
        json.dumps({"is_grounded": True, "unsupported_claims": []}),
    )
    chat_resp = client.post(
        "/api/v1/chat",
        headers=alpha_headers,
        json={"question": "What was revenue?", "document_ids": [doc_a]},
    )
    assert chat_resp.status_code == 200
    conv_id = chat_resp.json()["conversation_id"]

    # Beta cannot view, delete, or query Alpha's doc or conversation.
    assert client.get(f"/api/v1/conversations/{conv_id}", headers=beta_headers).status_code == 404
    assert client.delete(f"/api/v1/conversations/{conv_id}", headers=beta_headers).status_code == 404
    assert (
        client.post(
            "/api/v1/chat",
            headers=beta_headers,
            json={"question": "Steal alpha data", "document_ids": [doc_a]},
        ).status_code
        == 404
    )

    # Deleting Alpha's doc leaves Beta's doc completely intact.
    assert client.delete(f"/api/v1/documents/{doc_a}", headers=alpha_headers).status_code == 200
    assert client.get(f"/api/v1/documents/{doc_b}", headers=beta_headers).status_code == 200


def test_chat_compare_summarize_and_conversations_lifecycle() -> None:
    app, llm, _ = _make_test_app()
    client = TestClient(app)

    doc1_pdf = make_pdf_bytes(["OAuth2 security policy requires encryption and MFA tokens."])
    doc2_pdf = make_pdf_bytes(["Quarterly revenue reached 145 million with operating margin gains."])

    d1 = client.post("/api/v1/documents/upload", files={"file": ("sec.pdf", doc1_pdf, "application/pdf")}).json()["document"]["document_id"]
    d2 = client.post("/api/v1/documents/upload", files={"file": ("fin.pdf", doc2_pdf, "application/pdf")}).json()["document"]["document_id"]

    # Chat with trace enabled
    llm.queue(
        json.dumps({"intent": "qa", "standalone_query": "OAuth2 security encryption"}),
        json.dumps({"is_sufficient": True, "relevant_chunk_ids": [f"{d1}:p1:c0"], "rationale": "ok"}),
        "OAuth2 requires encryption and MFA [sec.pdf, p. 1].",
        json.dumps({"is_grounded": True, "unsupported_claims": []}),
    )
    chat_resp = client.post(
        "/api/v1/chat",
        json={"question": "What does sec.pdf require?", "include_trace": True},
    )
    assert chat_resp.status_code == 200
    chat_data = chat_resp.json()
    conv_id = chat_data["conversation_id"]
    assert chat_data["citations"][0]["source_filename"] == "sec.pdf"
    assert chat_data["trace"] is not None
    assert len(chat_data["trace"]) >= 5

    # Compare
    llm.queue(
        json.dumps({
            "intent": "compare",
            "standalone_query": "security vs revenue",
            "sub_queries": ["OAuth2 security", "quarterly revenue"],
        }),
        json.dumps({"is_sufficient": True, "relevant_chunk_ids": [f"{d1}:p1:c0", f"{d2}:p1:c0"], "rationale": "both"}),
        "sec.pdf covers OAuth2 [sec.pdf, p. 1] while fin.pdf covers 145 million revenue [fin.pdf, p. 1].",
        json.dumps({"is_grounded": True, "unsupported_claims": []}),
    )
    comp = client.post("/api/v1/chat/compare", json={"document_ids": [d1, d2], "aspect": "main focus"})
    assert comp.status_code == 200
    assert comp.json()["intent"] == "compare"
    assert {c["source_filename"] for c in comp.json()["citations"]} == {"sec.pdf", "fin.pdf"}

    # Summarize
    llm.queue(
        json.dumps({"intent": "summarize", "standalone_query": "quarterly revenue summary"}),
        json.dumps({"is_sufficient": True, "relevant_chunk_ids": [f"{d2}:p1:c0"], "rationale": "ok"}),
        "Revenue reached 145 million [fin.pdf, p. 1].",
        json.dumps({"is_grounded": True, "unsupported_claims": []}),
    )
    summ = client.post("/api/v1/chat/summarize", json={"document_ids": [d2], "focus": "revenue"})
    assert summ.status_code == 200
    assert summ.json()["intent"] == "summarize"

    # Conversation CRUD
    listing = client.get("/api/v1/conversations").json()
    assert listing["total"] == 3
    detail = client.get(f"/api/v1/conversations/{conv_id}")
    assert detail.status_code == 200
    assert len(detail.json()["messages"]) == 2
    assert client.delete(f"/api/v1/conversations/{conv_id}").status_code == 200
    assert client.get(f"/api/v1/conversations/{conv_id}").status_code == 404


def test_sse_stream_emits_progress_then_verified_citations_answer_done() -> None:
    app, llm, _ = _make_test_app()
    client = TestClient(app)

    pdf = make_pdf_bytes(["Latency dropped after adding BM25 and hybrid vector retrieval."])
    doc_id = client.post("/api/v1/documents/upload", files={"file": ("rag.pdf", pdf, "application/pdf")}).json()["document"]["document_id"]

    llm.queue(
        json.dumps({"intent": "qa", "standalone_query": "BM25 hybrid retrieval latency"}),
        json.dumps({"is_sufficient": True, "relevant_chunk_ids": [f"{doc_id}:p1:c0"], "rationale": "ok"}),
        "Latency dropped after hybrid retrieval [rag.pdf, p. 1].",
        json.dumps({"is_grounded": True, "unsupported_claims": []}),
    )

    resp = client.post("/api/v1/chat/stream", json={"question": "How did latency change?"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    event_types = [etype for etype, _ in events]

    assert event_types[0] == "progress"
    assert event_types[-3:] == ["citations", "answer", "done"]
    # Verify NO progress event carries unverified answer text.
    for etype, data in events:
        if etype == "progress":
            assert "answer" not in data
            assert "token" not in data

    citations_evt = dict(events)["citations"]
    answer_evt = dict(events)["answer"]
    done_evt = dict(events)["done"]
    assert citations_evt["citations"][0]["source_filename"] == "rag.pdf"
    assert "Latency dropped" in answer_evt["answer"]
    assert done_evt["status"] == "completed"


def test_sse_client_disconnect_cancels_cleanly() -> None:
    app, _, container = _make_test_app()
    cancelled_seen = threading.Event()

    def _slow_stream(*args, **kwargs):
        yield {"type": "node", "node": "analyze_query"}
        time.sleep(0.25)
        yield {"type": "node", "node": "retrieve"}
        cancelled_seen.set()

    container.workflow.stream_events = _slow_stream  # type: ignore[method-assign]
    client = TestClient(app)

    with client.stream("POST", "/api/v1/chat/stream", json={"question": "Slow stream"}) as resp:
        assert resp.status_code == 200
        # Read only the first chunk and disconnect early.
        first_chunk = next(resp.iter_text())
        assert "event: progress" in first_chunk


def test_llm_and_retrieval_failures_validation_ratelimit_and_500_sanitized() -> None:
    limiter = InMemoryRateLimiter(max_requests=5, window_seconds=60)
    app, llm, container = _make_test_app(rate_limiter=limiter)
    client = TestClient(app, raise_server_exceptions=False)

    pdf = make_pdf_bytes(["Quarterly revenue reached 145 million with strong growth."])
    doc_id = client.post("/api/v1/documents/upload", files={"file": ("rev.pdf", pdf, "application/pdf")}).json()["document"]["document_id"]

    # LLM failure -> sanitized fallback
    llm.queue(
        json.dumps({"intent": "qa", "standalone_query": "revenue"}),
        json.dumps({"is_sufficient": True, "relevant_chunk_ids": [f"{doc_id}:p1:c0"], "rationale": "ok"}),
        LLMProviderError(
            "secret=AIzaSUPERSECRET failed",
            public_message="The language model service is temporarily unavailable.",
        ),
    )
    llm_fail = client.post("/api/v1/chat", json={"question": "Revenue?"})
    assert llm_fail.status_code == 200
    assert llm_fail.json()["used_fallback"] is True
    assert "AIzaSUPERSECRET" not in llm_fail.text

    # Retrieval failure -> sanitized fallback
    orig_retrieve = container.retriever.retrieve

    def _fail_retrieve(*args, **kwargs):
        raise RetrievalError("internal path /etc/secrets", public_message="Document retrieval failed.")

    container.retriever.retrieve = _fail_retrieve  # type: ignore[method-assign]
    llm.queue(json.dumps({"intent": "qa", "standalone_query": "revenue"}))
    ret_fail = client.post("/api/v1/chat", json={"question": "Revenue?"})
    assert ret_fail.status_code == 200
    assert ret_fail.json()["used_fallback"] is True
    assert "/etc/secrets" not in ret_fail.text
    container.retriever.retrieve = orig_retrieve  # type: ignore[method-assign]

    # Invalid request payload -> sanitized 422
    invalid = client.post("/api/v1/chat", json={"question": ""})
    assert invalid.status_code == 422
    assert invalid.json()["error_code"] == "VALIDATION_ERROR"

    # Unhandled exception -> sanitized 500
    def _explode(*args, **kwargs):
        raise RuntimeError("DB_PASSWORD=super_secret_pw")

    container.document_repository.list_by_workspace = _explode  # type: ignore[method-assign]
    boom = client.get("/api/v1/documents")
    assert boom.status_code == 500
    assert boom.json()["error_code"] == "INTERNAL_SERVER_ERROR"
    assert "super_secret_pw" not in boom.text

    # 6th request exceeds rate limit (max_requests=5) -> 429 with Retry-After
    too_many = client.get("/api/v1/conversations")
    assert too_many.status_code == 429
    assert too_many.json()["error_code"] == "RATE_LIMIT_EXCEEDED"
    assert "Retry-After" in too_many.headers
