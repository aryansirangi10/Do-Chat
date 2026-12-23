"""Chat, SSE streaming, comparison, and summarization endpoints."""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from backend.app.agent.models import AgentResponse
from backend.app.core.exceptions import DoChatError
from backend.app.core.logging import get_logger
from backend.app.core.rbac import Permission
from backend.app.core.security import AuthContext
from backend.app.dependencies.auth import enforce_rate_limit, get_chat_service, require_permission
from backend.app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    CompareRequest,
    SummarizeRequest,
)
from backend.app.schemas.common import ErrorResponse
from backend.app.services.chat_service import ChatService, to_chat_response

logger = get_logger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["chat"],
    dependencies=[Depends(enforce_rate_limit)],
    responses={
        401: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
)


def _format_sse(event: str, payload: dict[str, Any]) -> str:
    """Serialize a Server-Sent Event frame with JSON data."""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("", response_model=ChatResponse, summary="Ask a question against workspace documents")
def chat(
    payload: ChatRequest,
    auth: AuthContext = Depends(require_permission(Permission.CHAT_QUERY)),
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    return service.ask(
        question=payload.question,
        auth=auth,
        conversation_id=payload.conversation_id,
        document_ids=payload.document_ids,
        include_trace=payload.include_trace,
    )


@router.post(
    "/stream",
    summary="Stream progress events and final verified answer via SSE",
    description=(
        "Emits `progress` events as each LangGraph node executes without exposing unverified "
        "draft tokens. Once Stage 3 grounding and citation validation finish, emits `citations`, "
        "`answer`, and `done` (or sanitized `error` + `done`)."
    ),
    response_class=StreamingResponse,
)
async def chat_stream(
    request: Request,
    payload: ChatRequest,
    auth: AuthContext = Depends(require_permission(Permission.CHAT_QUERY)),
    service: ChatService = Depends(get_chat_service),
) -> StreamingResponse:
    conversation, sync_iterator = service.stream_ask(
        question=payload.question,
        auth=auth,
        conversation_id=payload.conversation_id,
        document_ids=payload.document_ids,
    )

    async def event_generator() -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        cancel_event = threading.Event()
        final_status = "completed"

        def _safe_enqueue(item: dict[str, Any] | None) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:
                # Event loop already closed after client disconnect.
                cancel_event.set()

        def _producer() -> None:
            try:
                for item in sync_iterator:
                    if cancel_event.is_set():
                        break
                    _safe_enqueue(item)
            except DoChatError as exc:
                _safe_enqueue({"type": "error", "error": exc.to_safe_dict()})
            except Exception as exc:
                logger.error("SSE workflow producer failed", extra={"error_type": type(exc).__name__})
                _safe_enqueue(
                    {
                        "type": "error",
                        "error": {
                            "error_code": "STREAM_ERROR",
                            "message": "An unexpected error occurred while processing your request.",
                        },
                    }
                )
            finally:
                _safe_enqueue(None)

        worker = threading.Thread(target=_producer, daemon=True)
        worker.start()

        try:
            yield _format_sse(
                "progress",
                {"node": "started", "conversation_id": conversation.conversation_id},
            )

            while True:
                if await request.is_disconnected():
                    logger.info(
                        "SSE client disconnected; cancelling producer",
                        extra={"conversation_id": conversation.conversation_id},
                    )
                    cancel_event.set()
                    return

                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.2)
                except TimeoutError:
                    continue

                if event is None:
                    break

                event_type = event.get("type")
                if event_type == "node":
                    yield _format_sse(
                        "progress",
                        {"node": str(event.get("node", "unknown"))},
                    )
                elif event_type == "final":
                    agent_resp = event.get("response")
                    if isinstance(agent_resp, AgentResponse):
                        service.save_stream_conversation(conversation, agent_resp.conversation)
                        chat_resp = to_chat_response(
                            agent_resp,
                            conversation_id=conversation.conversation_id,
                            include_trace=payload.include_trace,
                        )
                        final_status = "fallback" if chat_resp.used_fallback else "completed"
                        # Emit verified citations and final answer ONLY after Stage 3 checks finish.
                        yield _format_sse(
                            "citations",
                            {
                                "conversation_id": chat_resp.conversation_id,
                                "citations": [c.model_dump() for c in chat_resp.citations],
                            },
                        )
                        yield _format_sse("answer", chat_resp.model_dump())
                elif event_type == "error":
                    final_status = "error"
                    yield _format_sse("error", dict(event["error"]))

            yield _format_sse(
                "done",
                {"status": final_status, "conversation_id": conversation.conversation_id},
            )
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        finally:
            cancel_event.set()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/compare", response_model=ChatResponse, summary="Compare two or more documents")
def compare_documents(
    payload: CompareRequest,
    auth: AuthContext = Depends(require_permission(Permission.CHAT_QUERY)),
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    return service.compare(
        document_ids=payload.document_ids,
        aspect=payload.aspect,
        auth=auth,
        conversation_id=payload.conversation_id,
        include_trace=payload.include_trace,
    )


@router.post("/summarize", response_model=ChatResponse, summary="Summarize workspace documents")
def summarize_documents(
    payload: SummarizeRequest,
    auth: AuthContext = Depends(require_permission(Permission.CHAT_QUERY)),
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    return service.summarize(
        document_ids=payload.document_ids,
        focus=payload.focus,
        auth=auth,
        conversation_id=payload.conversation_id,
        include_trace=payload.include_trace,
    )
