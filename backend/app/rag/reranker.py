"""Reranker protocol and lazy CrossEncoder reranking implementation."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from backend.app.core.exceptions import RerankingError
from backend.app.core.logging import get_logger
from backend.app.rag.models import RetrievedChunk

logger = get_logger(__name__)


@runtime_checkable
class RerankerProtocol(Protocol):
    """Abstract reranker interface enabling deterministic unit tests without model weights."""

    @property
    def model_name(self) -> str: ...

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    """Lazy-initialized sentence-transformers CrossEncoder reranker."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        device: str = "cpu",
        batch_size: int = 16,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._batch_size = batch_size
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
                from sentence_transformers import CrossEncoder

                logger.info(
                    "Loading cross-encoder reranker",
                    extra={"model": self._model_name, "device": self._device},
                )
                self._model = CrossEncoder(self._model_name, device=self._device)
                logger.info("Cross-encoder reranker loaded", extra={"model": self._model_name})
            except Exception as exc:
                raise RerankingError(
                    f"Failed loading cross-encoder '{self._model_name}': {exc}",
                    public_message="The reranking model could not be initialized.",
                ) from exc
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        pairs = [(query, hit.chunk.content) for hit in candidates]
        try:
            model = self._get_model()
            raw_scores = model.predict(
                pairs,
                batch_size=self._batch_size,
                show_progress_bar=False,
            )
        except RerankingError:
            raise
        except Exception as exc:
            raise RerankingError(
                f"Cross-encoder scoring failed: {exc}",
                public_message="Unable to rerank retrieved results.",
            ) from exc

        rescored: list[RetrievedChunk] = []
        for hit, raw_score in zip(candidates, raw_scores, strict=True):
            score = float(raw_score)
            if score_threshold is not None and score < score_threshold:
                continue
            rescored.append(
                RetrievedChunk(
                    chunk=hit.chunk,
                    score=score,
                    retriever="hybrid+rerank",
                    rank=0,
                    dense_score=hit.dense_score,
                    bm25_score=hit.bm25_score,
                    rrf_score=hit.rrf_score,
                    rerank_score=score,
                )
            )

        rescored.sort(key=lambda item: item.score, reverse=True)
        if top_k is not None:
            rescored = rescored[:top_k]

        for new_rank, item in enumerate(rescored, start=1):
            item.rank = new_rank

        logger.info(
            "Cross-encoder reranking complete",
            extra={"input_count": len(candidates), "output_count": len(rescored)},
        )
        return rescored
