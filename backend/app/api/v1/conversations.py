"""Conversation history listing, inspection, and deletion endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.app.core.rbac import Permission
from backend.app.core.security import AuthContext
from backend.app.dependencies.auth import enforce_rate_limit, get_chat_service, require_permission
from backend.app.schemas.common import DeleteResponse, ErrorResponse
from backend.app.schemas.conversations import (
    ConversationDetailSchema,
    ConversationListResponse,
    ConversationSummarySchema,
    MessageSchema,
)
from backend.app.services.chat_service import ChatService

router = APIRouter(
    prefix="/conversations",
    tags=["conversations"],
    dependencies=[Depends(enforce_rate_limit)],
    responses={
        401: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
)


@router.get("", response_model=ConversationListResponse, summary="List workspace conversations")
def list_conversations(
    auth: AuthContext = Depends(require_permission(Permission.CONVERSATION_READ)),
    service: ChatService = Depends(get_chat_service),
) -> ConversationListResponse:
    records = service.list_conversations(auth=auth)
    summaries = [
        ConversationSummarySchema(
            conversation_id=rec.conversation_id,
            title=rec.title,
            message_count=len(rec.state.messages),
            has_summary=bool(rec.state.summary.strip()),
            created_at=rec.created_at,
            updated_at=rec.updated_at,
        )
        for rec in records
    ]
    return ConversationListResponse(conversations=summaries, total=len(summaries))


@router.get(
    "/{conversation_id}",
    response_model=ConversationDetailSchema,
    summary="Get conversation history and summary",
)
def get_conversation(
    conversation_id: str,
    auth: AuthContext = Depends(require_permission(Permission.CONVERSATION_READ)),
    service: ChatService = Depends(get_chat_service),
) -> ConversationDetailSchema:
    rec = service.get_conversation(conversation_id, auth=auth)
    return ConversationDetailSchema(
        conversation_id=rec.conversation_id,
        title=rec.title,
        summary=rec.state.summary,
        messages=[MessageSchema(role=m.role, content=m.content) for m in rec.state.messages],
        created_at=rec.created_at,
        updated_at=rec.updated_at,
    )


@router.delete(
    "/{conversation_id}",
    response_model=DeleteResponse,
    summary="Delete a conversation",
)
def delete_conversation(
    conversation_id: str,
    auth: AuthContext = Depends(require_permission(Permission.CONVERSATION_DELETE)),
    service: ChatService = Depends(get_chat_service),
) -> DeleteResponse:
    service.delete_conversation(conversation_id, auth=auth)
    return DeleteResponse(deleted=True, resource_id=conversation_id)
