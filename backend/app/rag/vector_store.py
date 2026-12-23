"""Vector store interface and pickle-free local FAISS implementation."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Protocol, runtime_checkable

import faiss
import numpy as np

from backend.app.core.exceptions import VectorStoreError
from backend.app.core.logging import get_logger
from backend.app.rag.embeddings import EmbeddingProvider
from backend.app.rag.models import ChunkDocument, MetadataFilter, RetrievedChunk

logger = get_logger(__name__)

_INDEX_FILENAME = "index.faiss"
_DOCSTORE_FILENAME = "docstore.json"
_SCHEMA_VERSION = 1


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """Common interface implemented by local FAISS (dev) and pgvector (prod, Stage 5)."""

    def add_documents(self, documents: list[ChunkDocument]) -> int: ...

    def delete_by_doc_id(self, doc_id: str, *, workspace_id: str | None = None) -> int: ...

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]: ...

    def list_documents(self, *, workspace_id: str | None = None) -> list[ChunkDocument]: ...

    @property
    def count(self) -> int: ...

    def save(self, directory: str | Path) -> None: ...

    def load(self, directory: str | Path) -> bool: ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Normalize rows to unit L2 length so inner product equals cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (matrix / norms).astype(np.float32)


class FAISSVectorStore:
    """Pickle-free FAISS vector store using binary ``index.faiss`` + JSON ``docstore.json``.

    Stores L2-normalized vectors in ``IndexFlatIP`` so scores are true cosine similarities
    in ``[-1, 1]`` (avoiding ambiguous L2 distance transforms). Never uses ``pickle`` or
    ``allow_dangerous_deserialization=True``.
    """

    def __init__(self, embedding_provider: EmbeddingProvider) -> None:
        self._embedder = embedding_provider
        self._index: faiss.IndexFlatIP | None = None
        self._documents: list[ChunkDocument] = []
        self._vectors: np.ndarray | None = None
        self._dimension: int | None = None

    @property
    def count(self) -> int:
        return len(self._documents)

    @property
    def is_ready(self) -> bool:
        return self._index is not None and len(self._documents) > 0

    def add_documents(self, documents: list[ChunkDocument]) -> int:
        """Add or update chunks by ``chunk_id``, preserving incremental indexing."""
        if not documents:
            return 0

        existing_ids = {doc.chunk_id for doc in self._documents}
        new_docs = [doc for doc in documents if doc.chunk_id not in existing_ids]
        if not new_docs:
            return 0

        raw_vectors = self._embedder.embed_documents([doc.content for doc in new_docs])
        matrix = np.asarray(raw_vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(new_docs):
            raise VectorStoreError(
                f"Embedding matrix shape mismatch: expected ({len(new_docs)}, D), got {matrix.shape}.",
                public_message="Failed indexing documents due to invalid embedding output.",
            )

        matrix = _l2_normalize(matrix)
        dim = int(matrix.shape[1])

        if self._dimension is None:
            self._dimension = dim
            self._index = faiss.IndexFlatIP(dim)
            self._vectors = matrix
        elif dim != self._dimension:
            raise VectorStoreError(
                f"Embedding dimension mismatch: index={self._dimension}, incoming={dim}.",
                public_message="Document embeddings do not match the existing index dimensions.",
            )
        else:
            assert self._vectors is not None
            self._vectors = np.vstack([self._vectors, matrix])

        assert self._index is not None
        self._index.add(matrix)
        self._documents.extend(new_docs)

        logger.info(
            "Added chunks to FAISS store",
            extra={"added": len(new_docs), "total": len(self._documents), "dimension": dim},
        )
        return len(new_docs)

    def delete_by_doc_id(self, doc_id: str, *, workspace_id: str | None = None) -> int:
        """Remove all chunks belonging to *doc_id* (optionally scoped to *workspace_id*)."""
        if not self._documents or self._vectors is None:
            return 0

        keep_indices = [
            idx
            for idx, doc in enumerate(self._documents)
            if not (
                doc.doc_id == doc_id
                and (workspace_id is None or doc.workspace_id == workspace_id)
            )
        ]
        removed = len(self._documents) - len(keep_indices)
        if removed == 0:
            return 0

        self._documents = [self._documents[idx] for idx in keep_indices]
        if not keep_indices:
            self._index = None
            self._vectors = None
            self._dimension = None
        else:
            kept_vectors = np.ascontiguousarray(self._vectors[keep_indices], dtype=np.float32)
            self._vectors = kept_vectors
            assert self._dimension is not None
            new_index = faiss.IndexFlatIP(self._dimension)
            new_index.add(kept_vectors)
            self._index = new_index

        logger.info(
            "Deleted document from FAISS store",
            extra={"doc_id": doc_id, "removed_chunks": removed, "remaining": len(self._documents)},
        )
        return removed

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Run cosine similarity search with optional strict metadata filtering."""
        if not self.is_ready or self._index is None or top_k <= 0:
            return []

        query_vec = np.asarray([self._embedder.embed_query(query)], dtype=np.float32)
        if self._dimension is not None and query_vec.shape[1] != self._dimension:
            raise VectorStoreError(
                f"Query embedding dim {query_vec.shape[1]} != index dim {self._dimension}.",
                public_message="Query embedding dimensions do not match the index.",
            )
        query_vec = _l2_normalize(query_vec)

        # When filtering is active, score all candidates so strict filters never miss top hits.
        fetch_k = len(self._documents) if filters is not None else min(top_k, len(self._documents))
        scores, indices = self._index.search(query_vec, fetch_k)

        results: list[RetrievedChunk] = []
        for raw_score, raw_idx in zip(scores[0], indices[0], strict=True):
            idx = int(raw_idx)
            if idx < 0 or idx >= len(self._documents):
                continue
            doc = self._documents[idx]
            if filters is not None and not filters.matches(doc):
                continue
            cosine = float(raw_score)
            results.append(
                RetrievedChunk(
                    chunk=doc,
                    score=cosine,
                    retriever="dense_faiss",
                    rank=len(results) + 1,
                    dense_score=cosine,
                )
            )
            if len(results) >= top_k:
                break

        logger.info(
            "Dense FAISS search complete",
            extra={"hits": len(results), "top_k": top_k, "filtered": filters is not None},
        )
        return results

    def list_documents(self, *, workspace_id: str | None = None) -> list[ChunkDocument]:
        if workspace_id is None:
            return list(self._documents)
        return [doc for doc in self._documents if doc.workspace_id == workspace_id]

    def save(self, directory: str | Path) -> None:
        """Persist binary FAISS index and JSON metadata sidecar atomically (zero pickle)."""
        if self._index is None or self._dimension is None:
            raise VectorStoreError(
                "Cannot save an empty FAISS vector store.",
                public_message="No indexed documents are available to save.",
            )
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)

        index_path = target / _INDEX_FILENAME
        docstore_path = target / _DOCSTORE_FILENAME
        tmp_index = target / f".{_INDEX_FILENAME}.tmp"
        tmp_docstore = target / f".{_DOCSTORE_FILENAME}.tmp"

        payload = {
            "schema_version": _SCHEMA_VERSION,
            "embedding_model": self._embedder.model_name,
            "dimension": self._dimension,
            "documents": [doc.to_dict() for doc in self._documents],
        }

        try:
            faiss.write_index(self._index, str(tmp_index))
            tmp_docstore.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_index, index_path)
            os.replace(tmp_docstore, docstore_path)
        except Exception as exc:
            tmp_index.unlink(missing_ok=True)
            tmp_docstore.unlink(missing_ok=True)
            raise VectorStoreError(
                f"Failed saving FAISS store to '{target}': {exc}",
                public_message="Unable to persist the vector index.",
            ) from exc

        logger.info(
            "FAISS store saved (pickle-free JSON sidecar)",
            extra={"directory": str(target), "chunks": len(self._documents)},
        )

    def load(self, directory: str | Path) -> bool:
        """Load binary FAISS index and validate JSON metadata sidecar (zero pickle)."""
        target = Path(directory)
        index_path = target / _INDEX_FILENAME
        docstore_path = target / _DOCSTORE_FILENAME

        if not index_path.is_file() or not docstore_path.is_file():
            return False

        try:
            raw_meta = json.loads(docstore_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise VectorStoreError(
                f"Failed reading docstore JSON from '{docstore_path}': {exc}",
                public_message="The saved index metadata is corrupted.",
                code="DOCSTORE_CORRUPTED",
            ) from exc

        if raw_meta.get("schema_version") != _SCHEMA_VERSION:
            raise VectorStoreError(
                f"Unsupported docstore schema_version: {raw_meta.get('schema_version')}",
                public_message="The saved index version is incompatible.",
                code="DOCSTORE_SCHEMA_MISMATCH",
            )

        stored_model = raw_meta.get("embedding_model")
        if stored_model and stored_model != self._embedder.model_name:
            raise VectorStoreError(
                f"Index built with '{stored_model}', current embedder is '{self._embedder.model_name}'.",
                public_message="The saved index was built with a different embedding model.",
                code="EMBEDDING_MODEL_MISMATCH",
            )

        try:
            docs = [ChunkDocument.from_dict(item) for item in raw_meta["documents"]]
            index = faiss.read_index(str(index_path))
        except Exception as exc:
            raise VectorStoreError(
                f"Failed loading FAISS artifacts from '{target}': {exc}",
                public_message="The saved vector index could not be loaded.",
                code="INDEX_CORRUPTED",
            ) from exc

        if not isinstance(index, faiss.IndexFlatIP):
            raise VectorStoreError(
                f"Unexpected FAISS index type: {type(index).__name__}",
                public_message="The saved vector index format is unsupported.",
            )

        if index.ntotal != len(docs):
            raise VectorStoreError(
                f"FAISS vector count ({index.ntotal}) != docstore count ({len(docs)}).",
                public_message="The saved vector index is out of sync with its metadata.",
                code="INDEX_METADATA_MISMATCH",
            )

        self._index = index
        self._documents = docs
        self._dimension = int(index.d)
        if index.ntotal > 0:
            self._vectors = index.reconstruct_n(0, index.ntotal).astype(np.float32)
        else:
            self._vectors = None

        logger.info(
            "FAISS store loaded (pickle-free)",
            extra={"directory": str(target), "chunks": len(self._documents), "dimension": self._dimension},
        )
        return True
