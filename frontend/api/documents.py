"""Documents API wrapper."""

from __future__ import annotations

from typing import Any

from frontend.api.client import APIClient


class DocumentsAPI:
    def __init__(self, client: APIClient) -> None:
        self._client = client

    def upload(self, *, filename: str, data: bytes) -> dict[str, Any]:
        return self._client.request(
            "POST",
            "/api/v1/documents/upload",
            files={"file": (filename, data, "application/pdf")},
        )

    def list_documents(self) -> dict[str, Any]:
        return self._client.request("GET", "/api/v1/documents")

    def get_document(self, document_id: str) -> dict[str, Any]:
        return self._client.request("GET", f"/api/v1/documents/{document_id}")

    def delete_document(self, document_id: str) -> dict[str, Any]:
        return self._client.request("DELETE", f"/api/v1/documents/{document_id}")
