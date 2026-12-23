"""Document object storage exports."""

from backend.app.storage.local import LocalFileObjectStorage
from backend.app.storage.protocols import ObjectStorageProtocol

__all__ = ["LocalFileObjectStorage", "ObjectStorageProtocol"]
