"""Tests for grounded baseline generation, pipeline behavior, and evaluation."""

from __future__ import annotations

from src.evaluate import evaluate
from src.generator import NO_ANSWER, RAGGenerator
from src.pipeline import TCMQAPipeline


DOCUMENT = {
    "doc_id": "doc_1",
    "chunk_id": "doc_1_chunk_0001",
    "title": "测试文献",
    "content": "四君子汤由人参、白术、茯苓、甘草组成。四君子汤主治脾胃气虚证。",
    "source": "test.txt",
    "score": 0.9,
}


class FakeRetriever:
    def __init__(self, documents):
        self.documents = documents

    def search(self, query, top_k=5, score_threshold=0.3, **kwargs):
        return self.documents[:top_k]


class FakeReader:
    def answer(self, question, context):
        return {"answer": "脾胃气虚证", "confidence": 0.95, "error": None}


class FailingReader:
    def answer(self, question, context):
        return {"answer": "", "confidence": 0.0, "error": "模型不可用"}


def test_rag_generator_uses_retrieved_sentences_only():
    result = RAGGenerator().generate("四君子汤主治什么证候？", [DOCUMENT])

    assert "脾胃气虚证" in result["answer"]
    assert "由人参" not in result["answer"]
    assert result["evidence"] == [DOCUMENT]
    assert "严格根据" in result["prompt"]


def test_rag_generator_keeps_only_sentences_close_to_best_match():
    document = {
        **DOCUMENT,
        "content": (
            "无症状胆囊结石可不作治疗，但应定期观察。"
            "有症状的胆囊结石可采用胆囊切除术。"
            "胆囊结石一般不产生胆绞痛。"
        ),
    }

    result = RAGGenerator().generate("什么类型的胆囊结石可不作治疗？", [document])

    assert result["answer"] == "无症状胆囊结石可不作治疗，但应定期观察。"


def test_rag_generator_normalizes_spoken_symptom_and_prefers_explanation():
    documents = [
        {
            **DOCUMENT,
            "doc_id": "classical",
            "chunk_id": "classical_1",
            "content": "偏头痛者，由风邪客于阳经，其经偏虚，邪气凑于一边，故谓之偏头痛也。",
            "score": 0.78,
        },
        {
            **DOCUMENT,
            "doc_id": "misleading",
            "chunk_id": "misleading_1",
            "content": "黄帝说：有人患头痛已经多年不愈这是怎么得的？叫做什么病呢？",
            "score": 0.71,
        },
    ]

    result = RAGGenerator().generate(
        "我偏头疼犯了，怎么办？这有可能是什么病？", documents
    )

    assert result["answer"].startswith("偏头痛者")
    assert result["evidence"][0]["doc_id"] == "classical"


def test_pipeline_adds_warning_for_personal_medical_question():
    symptom_document = {
        **DOCUMENT,
        "content": "胃痛可能与饮食不节有关，应结合其他症状辨证。",
    }
    result = TCMQAPipeline(retriever=FakeRetriever([symptom_document])).answer(
        "我胃痛怎么办？", mode="rag"
    )

    assert "不能据此进行医疗诊断" in result["message"]


def test_pipeline_rag_and_reader_modes():
    rag_pipeline = TCMQAPipeline(retriever=FakeRetriever([DOCUMENT]))
    rag = rag_pipeline.answer("四君子汤主治什么证候？", mode="rag")
    assert rag["mode"] == "rag"
    assert rag["evidence"]

    reader_pipeline = TCMQAPipeline(
        retriever=FakeRetriever([DOCUMENT]), reader=FakeReader()
    )
    reader = reader_pipeline.answer("四君子汤主治什么证候？", mode="reader")
    assert reader["answer"] == "脾胃气虚证"
    assert "confidence" in reader["message"]


def test_pipeline_handles_no_results_and_reader_failure():
    empty = TCMQAPipeline(retriever=FakeRetriever([])).answer("无结果问题")
    assert empty["answer"] == NO_ANSWER
    assert not empty["evidence"]

    failed = TCMQAPipeline(
        retriever=FakeRetriever([DOCUMENT]), reader=FailingReader()
    ).answer("四君子汤主治什么证候？", mode="reader")
    assert failed["answer"] == NO_ANSWER
    assert failed["message"] == "模型不可用"


def test_evaluate_creates_template_when_samples_missing(tmp_path):
    samples_dir = tmp_path / "qa_samples"
    output = tmp_path / "evaluation_results.json"

    result = evaluate(samples_dir, output, retriever=FakeRetriever([]))

    assert result["status"] == "no_samples"
    assert output.exists()
    assert (samples_dir / "evaluation_template.csv").exists()


def test_evaluate_metrics_with_fake_retriever(tmp_path):
    samples = tmp_path / "samples.json"
    samples.write_text(
        '[{"question":"四君子汤主治什么证候？","answer":"脾胃气虚证",'
        '"relevant_chunk_id":"doc_1_chunk_0001"}]',
        encoding="utf-8",
    )
    output = tmp_path / "results.json"

    result = evaluate(
        samples, output, retriever=FakeRetriever([DOCUMENT]), max_samples=1
    )

    assert result["retrieval"]["Recall@1"] == 1.0
    assert result["answer"]["character_F1"] > 0
    assert result["total_sample_count"] == 1
