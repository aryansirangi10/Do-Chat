"""Versioned v1 API router aggregator."""

from fastapi import APIRouter

from backend.app.api.v1 import auth, chat, conversations, documents, workspaces

api_v1_router = APIRouter(prefix="/api/v1")
api_v1_router.include_router(auth.router)
api_v1_router.include_router(workspaces.router)
api_v1_router.include_router(documents.router)
api_v1_router.include_router(chat.router)
api_v1_router.include_router(conversations.router)

__all__ = ["api_v1_router"]
