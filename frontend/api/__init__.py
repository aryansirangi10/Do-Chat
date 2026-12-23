"""Frontend API wrapper exports."""

from frontend.api.auth import AuthAPI
from frontend.api.chat import ChatAPI
from frontend.api.client import APIClient, APIError, SSEEvent, parse_sse_lines
from frontend.api.documents import DocumentsAPI
from frontend.api.workspaces import WorkspacesAPI

__all__ = [
    "APIClient",
    "APIError",
    "AuthAPI",
    "ChatAPI",
    "DocumentsAPI",
    "SSEEvent",
    "WorkspacesAPI",
    "parse_sse_lines",
]
