"""Tests for BM25, source routing, hybrid fusion, and reranker fallback."""

from __future__ import annotations

from src.bm25_retriever import BM25Retriever
from src.reranker import BGEReranker
from src.retriever import Retriever
from src.source_router import infer_source_type


METADATA = [
    {
        "doc_id": "teacher",
        "chunk_id": "teacher_1",
        "title": "现代问答",
        "content": "偏头痛发作时应结合伴随症状就医评估。",
        "source": "中医问答系统.json",
        "source_type": "teacher_qa",
    },
    {
        "doc_id": "classical",
        "chunk_id": "classical_1",
        "title": "古籍",
        "content": "偏头痛者，由风邪客于阳经。",
        "source": "classical_tcm_canon/test.json",
        "source_type": "classical_tcm",
    },
]


class FakeVectorRetriever:
    metadata = METADATA

    def search(self, query, top_k=30, score_threshold=0.3, search_scope="all"):
        return [
            {
                **METADATA[1],
                "vector_score": 0.9,
                "bm25_score": None,
                "score": 0.9,
            },
            {
                **METADATA[0],
                "vector_score": 0.85,
                "bm25_score": None,
                "score": 0.85,
            },
        ]


def test_source_type_inference():
    assert infer_source_type(source="中医问答系统.json") == "teacher_qa"
    assert infer_source_type(doc_id="canon-伤寒论-0001") == "classical_tcm"
    assert infer_source_type(raw_path="public_medical/a.json") == "public_medical"


def test_bm25_exact_term_and_scope_filtering():
    retriever = BM25Retriever(METADATA)

    teacher = retriever.search("就医评估", top_k=5, search_scope="teacher")
    classical = retriever.search("风邪客于阳经", top_k=5, search_scope="classical")

    assert teacher[0]["chunk_id"] == "teacher_1"
    assert classical[0]["chunk_id"] == "classical_1"
    assert teacher[0]["bm25_score"] > 0


def test_personal_question_routes_teacher_ahead_when_reranker_disabled(tmp_path):
    hybrid = Retriever(
        tmp_path,
        enable_reranker=False,
        vector_retriever=FakeVectorRetriever(),
        bm25_retriever=BM25Retriever(METADATA),
    )

    results = hybrid.search(
        "我偏头痛犯了怎么办？",
        top_k=2,
        score_threshold=None,
        search_scope="all",
        use_reranker=False,
    )

    assert results[0]["source_type"] == "teacher_qa"
    assert results[0]["routing_bonus"] > results[1]["routing_bonus"]
    assert any(item["source_type"] == "classical_tcm" for item in results)


def test_reranker_load_failure_falls_back(monkeypatch):
    reranker = BGEReranker("missing-model", enabled=True, allow_download=False)
    monkeypatch.setattr(reranker, "_load", lambda: setattr(reranker, "_load_error", "missing"))
    candidates = [
        {"chunk_id": "a", "fallback_score": 0.2, "source_type": "modern_tcm"},
        {"chunk_id": "b", "fallback_score": 0.8, "source_type": "modern_tcm"},
    ]

    results = reranker.rerank("问题", candidates, top_k=1)

    assert results[0]["chunk_id"] == "b"
    assert results[0]["reranker_used"] is False
