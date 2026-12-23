"""Embedding provider protocol and lazy HuggingFace sentence-transformers implementation."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from backend.app.core.exceptions import EmbeddingError
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Abstract interface shared by FAISS, pgvector, and test doubles."""

    @property
    def model_name(self) -> str: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class HuggingFaceEmbeddingsProvider:
    """Lazy-initialized SentenceTransformer provider.

    Defers importing PyTorch/transformers and downloading weights until the first
    embedding call, avoiding unnecessary memory usage at startup and during unit tests.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        device: str = "cpu",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._batch_size = batch_size
        self._normalize_embeddings = normalize_embeddings
        self._model = None

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _get_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info(
                    "Loading embedding model",
                    extra={"model": self._model_name, "device": self._device},
                )
                self._model = SentenceTransformer(self._model_name, device=self._device)
                logger.info("Embedding model loaded", extra={"model": self._model_name})
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed loading embedding model '{self._model_name}': {exc}",
                    public_message="The embedding model could not be initialized.",
                ) from exc
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            model = self._get_model()
            vectors = model.encode(
                texts,
                batch_size=self._batch_size,
                normalize_embeddings=self._normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return vectors.astype("float32").tolist()
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"Failed embedding {len(texts)} document chunks: {exc}",
                public_message="Unable to generate document embeddings.",
            ) from exc

    def embed_query(self, query: str) -> list[float]:
        if not query or not query.strip():
            raise EmbeddingError(
                "Attempted to embed empty query.",
                public_message="Query text cannot be empty.",
                code="EMPTY_QUERY",
            )
        return self.embed_documents([query.strip()])[0]
