"""Unit tests for Stage 5 object storage, UUID coercion, vector validation, and FAISS compatibility."""

from __future__ import annotations

import math

import pytest

from backend.app.core.exceptions import StorageError, VectorStoreError
from backend.app.db.base import coerce_uuid
from backend.app.db.models import DEFAULT_EMBEDDING_DIMENSION
from backend.app.rag.pgvector_store import _normalize_vector
from backend.app.storage.local import LocalFileObjectStorage


def test_local_object_storage_roundtrip_and_traversal_blocked(tmp_path) -> None:
    storage = LocalFileObjectStorage(tmp_path)
    key = storage.put(workspace_id="ws_alpha", object_name="../../evil/report.pdf", data=b"%PDF-1.7 test")
    assert storage.exists(storage_key=key, workspace_id="ws_alpha") is True
    assert storage.get(storage_key=key, workspace_id="ws_alpha") == b"%PDF-1.7 test"

    # Cross-workspace read must be rejected as path traversal outside ws_beta dir.
    with pytest.raises(StorageError) as exc_info:
        storage.get(storage_key=key, workspace_id="ws_beta")
    assert exc_info.value.code == "STORAGE_PATH_TRAVERSAL"

    # Direct traversal key rejected.
    with pytest.raises(StorageError):
        storage.get(storage_key="../outside.pdf", workspace_id="ws_alpha")

    assert storage.delete(storage_key=key, workspace_id="ws_alpha") is True
    assert storage.exists(storage_key=key, workspace_id="ws_alpha") is False


def test_coerce_uuid_is_deterministic_and_scoped() -> None:
    u1 = coerce_uuid("ws_alpha", scope="workspace")
    u2 = coerce_uuid("ws_alpha", scope="workspace")
    u3 = coerce_uuid("ws_alpha", scope="document")
    assert u1 == u2
    assert u1 != u3
    assert coerce_uuid(u1, scope="other") == u1


def test_normalize_vector_normalizes_and_rejects_dimension_mismatch() -> None:
    vec = [3.0, 4.0] + [0.0] * (DEFAULT_EMBEDDING_DIMENSION - 2)
    normed = _normalize_vector(vec, DEFAULT_EMBEDDING_DIMENSION)
    assert len(normed) == DEFAULT_EMBEDDING_DIMENSION
    assert math.sqrt(sum(v * v for v in normed)) == pytest.approx(1.0, abs=1e-5)

    with pytest.raises(VectorStoreError) as exc_info:
        _normalize_vector([1.0, 2.0, 3.0], DEFAULT_EMBEDDING_DIMENSION)
    assert exc_info.value.code == "EMBEDDING_DIMENSION_MISMATCH"
