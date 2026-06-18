"""Interface-level tests for index persistence and retrieval without model downloads."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np

import src.build_index as build_index_module
import src.retriever as retriever_module


class FakeEmbeddingModel:
    """Return deterministic normalized vectors for test texts."""

    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            vector = np.array(
                [1.0, 0.0] if ("脾胃" in text or "四君子汤" in text) else [0.0, 1.0],
                dtype=np.float32,
            )
            vectors.append(vector)
        return np.vstack(vectors)


class FakeIndexFlatIP:
    """Minimal IndexFlatIP-compatible implementation."""

    def __init__(self, dimension):
        self.dimension = dimension
        self.vectors = np.empty((0, dimension), dtype=np.float32)

    @property
    def ntotal(self):
        return len(self.vectors)

    def add(self, vectors):
        self.vectors = np.asarray(vectors, dtype=np.float32)

    def search(self, queries, limit):
        similarities = np.asarray(queries) @ self.vectors.T
        indices = np.argsort(-similarities, axis=1)[:, :limit]
        scores = np.take_along_axis(similarities, indices, axis=1)
        return scores.astype(np.float32), indices.astype(np.int64)


def test_build_reload_top_k_and_threshold(tmp_path, monkeypatch):
    registry = {}

    def write_index(index, path):
        registry[path] = index
        open(path, "wb").close()

    fake_faiss = SimpleNamespace(
        IndexFlatIP=FakeIndexFlatIP,
        write_index=write_index,
        read_index=lambda path: registry[path],
    )
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)
    monkeypatch.setattr(
        build_index_module, "load_embedding_model", lambda model_name: FakeEmbeddingModel()
    )
    monkeypatch.setattr(
        retriever_module, "load_embedding_model", lambda model_name: FakeEmbeddingModel()
    )

    chunks = [
        {
            "doc_id": "doc_1",
            "chunk_id": "doc_1_chunk_0001",
            "title": "方剂",
            "content": "四君子汤主治脾胃气虚证。",
            "source": "a.txt",
            "source_type": "teacher_qa",
        },
        {
            "doc_id": "doc_2",
            "chunk_id": "doc_2_chunk_0001",
            "title": "药材",
            "content": "黄连清热燥湿。",
            "source": "b.txt",
            "source_type": "classical_tcm",
        },
    ]
    config = build_index_module.build_faiss_index(chunks, tmp_path, "fake-model")
    retriever = retriever_module.Retriever(tmp_path, enable_reranker=False)

    results = retriever.search("脾胃气虚如何治疗？", top_k=2, score_threshold=0.5)

    assert config["document_count"] == 2
    assert (tmp_path / "index.faiss").exists()
    assert (tmp_path / "metadata.json").exists()
    assert results[0]["chunk_id"] == "doc_1_chunk_0001"
    assert len(results) == 1
    assert results[0]["source_type"] == "teacher_qa"
    assert "bm25_score" in results[0]
    assert "vector_score" in results[0]

    classical = retriever.search(
        "黄连清热", top_k=2, score_threshold=None, search_scope="classical"
    )
    assert classical[0]["chunk_id"] == "doc_2_chunk_0001"
    assert all(item["source_type"] == "classical_tcm" for item in classical)
