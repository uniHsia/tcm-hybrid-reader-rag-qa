"""Tests for Reader integration in the Hybrid RAG pipeline."""

from __future__ import annotations

from src.generator import NO_ANSWER
from src.pipeline import TCMQAPipeline
from src.reader import QAReader


DOC_LOW = {
    "doc_id": "doc_low",
    "chunk_id": "chunk_low",
    "title": "低置信文献",
    "content": "四君子汤也可见于方剂资料，但此片段信息较少。",
    "source": "low.json",
    "source_type": "teacher_qa",
    "score": 0.6,
}

DOC_HIGH = {
    "doc_id": "doc_high",
    "chunk_id": "chunk_high",
    "title": "高置信文献",
    "content": "四君子汤由人参、白术、茯苓、甘草组成，具有益气健脾之功。",
    "source": "high.json",
    "source_type": "modern_tcm",
    "score": 0.9,
}


class FakeRetriever:
    def __init__(self, documents):
        self.documents = documents

    def search(self, query, top_k=5, score_threshold=0.3, **kwargs):
        return self.documents[:top_k]


class MissingReader:
    def extract_answer(self, question, context):
        return {
            "answer": "",
            "confidence": 0.0,
            "start": -1,
            "end": -1,
            "source": "reader",
            "error": QAReader.missing_model_message("models/qa_reader"),
        }


class FakeSpanReader:
    def extract_answer(self, question, context):
        if "人参、白术、茯苓、甘草" in context:
            return {
                "answer": "人参、白术、茯苓、甘草",
                "confidence": 0.93,
                "start": context.find("人参"),
                "end": context.find("甘草") + len("甘草"),
                "source": "reader",
                "error": None,
            }
        return {
            "answer": "四君子汤",
            "confidence": 0.12,
            "start": 0,
            "end": 4,
            "source": "reader",
            "error": None,
        }


class CapturingLLM:
    def __init__(self):
        self.reader_result = None

    def generate(self, question, retrieved_docs, mode="api", reader_result=None):
        self.reader_result = reader_result
        return {
            "answer": "RAG 综合回答",
            "evidence": retrieved_docs,
            "answer_mode_requested": mode,
            "answer_mode_used": mode,
            "structured_answer": {
                "question_type": "knowledge",
                "summary": "RAG 综合回答",
                "explanation": "",
                "citations": [1],
                "safety_notice": "",
            },
            "safety_notice": "",
            "fallback_reason": "",
        }


def test_reader_missing_does_not_break_rag_or_reader_mode():
    """A missing Reader should add status fields but keep retrieval evidence."""

    llm = CapturingLLM()
    pipeline = TCMQAPipeline(
        retriever=FakeRetriever([DOC_HIGH]),
        reader=MissingReader(),
        llm_generator=llm,
    )

    rag = pipeline.answer("四君子汤由哪些药物组成？", mode="rag", answer_mode="api")

    assert rag["answer"] == "RAG 综合回答"
    assert rag["reader_used"] is False
    assert "train_reader.py" in rag["reader_message"]
    assert rag["evidence"]
    assert llm.reader_result["reader_used"] is False

    reader = pipeline.answer("四君子汤由哪些药物组成？", mode="reader")
    assert reader["answer"] == NO_ANSWER
    assert reader["reader_used"] is False
    assert "train_reader.py" in reader["reader_message"]
    assert reader["evidence"] == [DOC_HIGH]


def test_reader_mode_uses_highest_confidence_span():
    """Reader mode should return the best span and source metadata."""

    pipeline = TCMQAPipeline(
        retriever=FakeRetriever([DOC_LOW, DOC_HIGH]),
        reader=FakeSpanReader(),
        llm_generator=CapturingLLM(),
    )

    result = pipeline.answer("四君子汤由哪些药物组成？", mode="reader", top_k=2)

    assert result["answer"] == "人参、白术、茯苓、甘草"
    assert result["reader_used"] is True
    assert result["reader_confidence"] == 0.93
    assert result["reader_source_chunk_id"] == "chunk_high"
    assert result["reader_source_title"] == "高置信文献"
    assert result["evidence"] == [DOC_HIGH]


def test_rag_mode_passes_reader_result_to_llm_and_keeps_answer():
    """RAG answer remains LLM/baseline-driven while Reader is attached."""

    llm = CapturingLLM()
    pipeline = TCMQAPipeline(
        retriever=FakeRetriever([DOC_LOW, DOC_HIGH]),
        reader=FakeSpanReader(),
        llm_generator=llm,
    )

    result = pipeline.answer("四君子汤由哪些药物组成？", mode="rag", answer_mode="api")

    assert result["answer"] == "RAG 综合回答"
    assert result["reader_used"] is True
    assert result["reader_answer"] == "人参、白术、茯苓、甘草"
    assert llm.reader_result["reader_answer"] == "人参、白术、茯苓、甘草"
