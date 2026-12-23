"""Replaceable binary object-storage interface (keeps PDF blobs out of PostgreSQL)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ObjectStorageProtocol(Protocol):
    """Abstract storage contract for original PDF files (local disk or S3/GCS in production)."""

    def put(self, *, workspace_id: str, object_name: str, data: bytes) -> str: ...

    def get(self, *, storage_key: str, workspace_id: str) -> bytes: ...

    def delete(self, *, storage_key: str, workspace_id: str) -> bool: ...

    def exists(self, *, storage_key: str, workspace_id: str) -> bool: ...
