"""Unit tests for pickle-free FAISS, BM25, metadata filtering, RRF fusion, and hybrid retrieval."""

from __future__ import annotations

import json

import pytest

from backend.app.core.config import RAGConfig
from backend.app.core.exceptions import VectorStoreError
from backend.app.rag.bm25 import BM25Retriever
from backend.app.rag.hybrid import HybridRetriever, reciprocal_rank_fusion
from backend.app.rag.models import ChunkDocument, MetadataFilter, RetrievedChunk
from backend.app.rag.vector_store import FAISSVectorStore
from tests.conftest import FakeEmbeddingProvider


def test_rrf_fusion_boosts_items_present_in_both_rankings(sample_chunks: list[ChunkDocument]) -> None:
    doc_a, doc_b, doc_c = sample_chunks[0], sample_chunks[1], sample_chunks[2]
    dense = [
        RetrievedChunk(chunk=doc_a, score=0.92, retriever="dense_faiss", rank=1, dense_score=0.92),
        RetrievedChunk(chunk=doc_b, score=0.81, retriever="dense_faiss", rank=2, dense_score=0.81),
    ]
    bm25 = [
        RetrievedChunk(chunk=doc_c, score=4.2, retriever="bm25", rank=1, bm25_score=4.2),
        RetrievedChunk(chunk=doc_b, score=3.1, retriever="bm25", rank=2, bm25_score=3.1),
    ]

    fused = reciprocal_rank_fusion(dense, bm25, rrf_k=60, dense_weight=0.5, bm25_weight=0.5)

    # doc_b appears at rank 2 in both lists -> 0.5/62 + 0.5/62 = 1/62 > 0.5/61.
    assert fused[0].chunk.chunk_id == doc_b.chunk_id
    assert fused[0].rrf_score == pytest.approx(1.0 / 62.0)
    assert fused[0].dense_score == pytest.approx(0.81)
    assert fused[0].bm25_score == pytest.approx(3.1)
    assert [hit.rank for hit in fused] == [1, 2, 3]


def test_faiss_pickle_free_save_and_load_roundtrip(sample_chunks: list[ChunkDocument], tmp_path) -> None:
    embedder = FakeEmbeddingProvider()
    store = FAISSVectorStore(embedder)
    added = store.add_documents(sample_chunks)
    assert added == len(sample_chunks)

    save_dir = tmp_path / "faiss_store"
    store.save(save_dir)

    # Verify zero pickle artifacts are created on disk.
    files = {p.name for p in save_dir.iterdir()}
    assert files == {"index.faiss", "docstore.json"}
    assert not any(name.endswith(".pkl") for name in files)

    reloaded = FAISSVectorStore(embedder)
    assert reloaded.load(save_dir) is True
    assert reloaded.count == len(sample_chunks)

    hits = reloaded.search("OAuth2 encryption security", top_k=3, filters=MetadataFilter(workspace_id="ws_alpha"))
    assert hits
    assert all(hit.chunk.workspace_id == "ws_alpha" for hit in hits)


def test_faiss_rejects_mismatched_embedding_model_metadata(sample_chunks: list[ChunkDocument], tmp_path) -> None:
    store = FAISSVectorStore(FakeEmbeddingProvider(model_name="model-a"))
    store.add_documents(sample_chunks[:2])
    save_dir = tmp_path / "mismatch"
    store.save(save_dir)

    # Corrupt docstore metadata model check via different embedder.
    other = FAISSVectorStore(FakeEmbeddingProvider(model_name="model-b"))
    with pytest.raises(VectorStoreError) as exc_info:
        other.load(save_dir)
    assert exc_info.value.code == "EMBEDDING_MODEL_MISMATCH"


def test_faiss_rejects_corrupted_docstore_schema(sample_chunks: list[ChunkDocument], tmp_path) -> None:
    embedder = FakeEmbeddingProvider()
    store = FAISSVectorStore(embedder)
    store.add_documents(sample_chunks[:1])
    save_dir = tmp_path / "bad_schema"
    store.save(save_dir)

    docstore = save_dir / "docstore.json"
    meta = json.loads(docstore.read_text(encoding="utf-8"))
    meta["schema_version"] = 999
    docstore.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(VectorStoreError) as exc_info:
        FAISSVectorStore(embedder).load(save_dir)
    assert exc_info.value.code == "DOCSTORE_SCHEMA_MISMATCH"


def test_metadata_filtering_enforces_workspace_and_content_type(sample_chunks: list[ChunkDocument]) -> None:
    embedder = FakeEmbeddingProvider()
    faiss_store = FAISSVectorStore(embedder)
    bm25 = BM25Retriever()
    retriever = HybridRetriever(
        faiss_store,
        bm25,
        config=RAGConfig(enable_reranking=False, final_top_k=5),
    )
    retriever.index_documents(sample_chunks)

    # Cross-workspace isolation: ws_alpha must never retrieve ws_beta's document.
    alpha_hits = retriever.retrieve(
        "OAuth2 security encryption secrets rotation",
        filters=MetadataFilter(workspace_id="ws_alpha"),
    )
    assert alpha_hits
    assert all(hit.chunk.workspace_id == "ws_alpha" for hit in alpha_hits)
    assert all(hit.chunk.doc_id != "doc3" for hit in alpha_hits)

    # Filter specifically to table chunks in ws_alpha.
    table_hits = retriever.retrieve(
        "Q2 revenue margin",
        filters=MetadataFilter(workspace_id="ws_alpha", content_types=frozenset({"table"})),
    )
    assert len(table_hits) == 1
    assert table_hits[0].chunk.chunk_id == "doc2:p3:t0"


def test_hybrid_retrieval_finds_exact_bm25_identifier(sample_chunks: list[ChunkDocument]) -> None:
    embedder = FakeEmbeddingProvider()
    faiss_store = FAISSVectorStore(embedder)
    bm25 = BM25Retriever()
    retriever = HybridRetriever(
        faiss_store,
        bm25,
        config=RAGConfig(enable_reranking=False, final_top_k=3, dense_weight=0.4, bm25_weight=0.6),
    )
    retriever.index_documents(sample_chunks)

    hits = retriever.retrieve("ISO-27001 audit retention", filters=MetadataFilter(workspace_id="ws_alpha"))
    assert hits
    assert hits[0].chunk.chunk_id == "doc1:p2:c0"
    assert hits[0].bm25_score is not None


def test_delete_document_removes_from_both_stores_respecting_workspace(sample_chunks: list[ChunkDocument]) -> None:
    embedder = FakeEmbeddingProvider()
    faiss_store = FAISSVectorStore(embedder)
    bm25 = BM25Retriever()
    retriever = HybridRetriever(faiss_store, bm25, config=RAGConfig(enable_reranking=False))
    retriever.index_documents(sample_chunks)

    # Wrong workspace must delete zero chunks.
    assert retriever.delete_document("doc3", workspace_id="ws_alpha") == 0
    assert faiss_store.count == len(sample_chunks)
    assert bm25.count == len(sample_chunks)

    # Matching workspace deletes cleanly from both indexes.
    assert retriever.delete_document("doc3", workspace_id="ws_beta") == 1
    assert faiss_store.count == len(sample_chunks) - 1
    assert bm25.count == len(sample_chunks) - 1
