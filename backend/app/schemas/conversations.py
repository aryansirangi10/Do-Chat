"""Conversation history API schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class MessageSchema(BaseModel):
    """Single message within a stored conversation."""

    role: Literal["user", "assistant"]
    content: str


class ConversationSummarySchema(BaseModel):
    """Summary item for listing workspace conversations."""

    conversation_id: str
    title: str
    message_count: int = Field(ge=0)
    has_summary: bool = False
    created_at: datetime
    updated_at: datetime


class ConversationDetailSchema(BaseModel):
    """Full stored conversation state including rolling summary."""

    conversation_id: str
    title: str
    summary: str = ""
    messages: list[MessageSchema] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class ConversationListResponse(BaseModel):
    """List of conversations scoped strictly to the caller's workspace."""

    conversations: list[ConversationSummarySchema]
    total: int = Field(ge=0)
