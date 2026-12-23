"""Safe local filesystem object storage enforcing workspace boundaries and traversal checks."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

from backend.app.core.exceptions import StorageError
from backend.app.rag.validation import sanitize_filename


class LocalFileObjectStorage:
    """Stores PDF files under ``<base_dir>/<workspace_id>/<safe_name>`` with 0600 permissions."""

    def __init__(self, base_dir: Path | str) -> None:
        self._base_dir = Path(base_dir).resolve()

    def _safe_resolve(self, storage_key: str, *, workspace_id: str) -> Path:
        ws_dir = (self._base_dir / sanitize_filename(workspace_id).removesuffix(".pdf")).resolve()
        if self._base_dir not in ws_dir.parents and ws_dir != self._base_dir:
            raise StorageError("Invalid workspace storage path.", code="STORAGE_INVALID_PATH")
        candidate = (self._base_dir / storage_key).resolve()
        if ws_dir not in candidate.parents:
            raise StorageError(
                "Attempted path traversal outside workspace storage directory.",
                public_message="Invalid document storage key.",
                code="STORAGE_PATH_TRAVERSAL",
            )
        return candidate

    def put(self, *, workspace_id: str, object_name: str, data: bytes) -> str:
        ws_segment = sanitize_filename(workspace_id).removesuffix(".pdf")
        file_segment = sanitize_filename(object_name)
        storage_key = f"{ws_segment}/{file_segment}"
        target = self._safe_resolve(storage_key, workspace_id=workspace_id)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(data)
            with contextlib.suppress(OSError):
                os.chmod(tmp, 0o600)
            os.replace(tmp, target)
            return storage_key
        except OSError as exc:
            raise StorageError(
                f"Failed writing object '{storage_key}': {exc}",
                public_message="Unable to store uploaded document.",
            ) from exc

    def get(self, *, storage_key: str, workspace_id: str) -> bytes:
        target = self._safe_resolve(storage_key, workspace_id=workspace_id)
        if not target.is_file():
            raise StorageError("Stored document not found.", code="STORAGE_NOT_FOUND")
        return target.read_bytes()

    def delete(self, *, storage_key: str, workspace_id: str) -> bool:
        target = self._safe_resolve(storage_key, workspace_id=workspace_id)
        if not target.is_file():
            return False
        target.unlink()
        return True

    def exists(self, *, storage_key: str, workspace_id: str) -> bool:
        target = self._safe_resolve(storage_key, workspace_id=workspace_id)
        return target.is_file()
