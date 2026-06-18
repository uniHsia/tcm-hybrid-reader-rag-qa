"""Tests for structured API generation and baseline fallback behavior."""

from __future__ import annotations

import json
import re

import requests

from src.app_presenter import evidence_display_items, structured_answer_sections
from src.generator import RAGGenerator
from src.llm_generator import LLMGenerator, SAFETY_NOTICE
from src.pipeline import TCMQAPipeline


DOCUMENTS = [
    {
        "doc_id": f"doc_{index}",
        "chunk_id": f"chunk_{index}",
        "title": f"文献{index}",
        "content": "偏头痛相关文献依据，应结合症状及时就医。",
        "source": f"source_{index}.json",
        "source_type": "teacher_qa",
        "score": 0.9,
    }
    for index in range(1, 7)
]


class FakeResponse:
    def __init__(self, status_code=200, content=None):
        self.status_code = status_code
        self.content = content or {
            "summary": "文献认为应结合症状评估。",
            "explanation": "相关片段提示需结合症状处理。",
            "citations": [1, 2, 99],
            "safety_notice": "",
        }

    def json(self):
        message_content = (
            self.content
            if isinstance(self.content, str)
            else json.dumps(self.content, ensure_ascii=False)
        )
        return {
            "choices": [
                {"message": {"content": message_content}}
            ]
        }


class RecordingPost:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append((url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class RecordingRetriever:
    def __init__(self):
        self.top_ks = []

    def search(self, query, top_k=5, score_threshold=None, **kwargs):
        self.top_ks.append(top_k)
        return DOCUMENTS[:top_k]


def test_api_success_parses_json_filters_citations_and_adds_safety():
    post = RecordingPost(
        [
            FakeResponse(
                content={
                    "question_type": "personal_symptom",
                    "concise_answer": "现有文献只能提供相关方向，不能直接判断。",
                    "literature_basis": "文献[1]和[2]提到相关症状。",
                    "possible_directions": "可能与文献所述证候相关。",
                    "uncertainty_reason": "缺少完整症状和检查信息。",
                    "citations": [1, 2, 99],
                    "safety_notice": "",
                }
            )
        ]
    )
    generator = LLMGenerator(api_key="test-key", post=post)

    result = generator.generate("我偏头痛怎么办？", DOCUMENTS[:5], mode="api")

    assert result["answer_mode_used"] == "api"
    assert result["structured_answer"]["citations"] == [1, 2]
    assert result["safety_notice"] == SAFETY_NOTICE
    assert [item["chunk_id"] for item in result["evidence"]] == [
        "chunk_1",
        "chunk_2",
        "chunk_3",
        "chunk_4",
        "chunk_5",
    ]
    assert [item["citation_id"] for item in result["evidence"]] == [1, 2, 3, 4, 5]
    assert "Authorization" in post.calls[0][1]["headers"]


def test_missing_key_invalid_json_and_local_mode_fall_back():
    missing = LLMGenerator(api_key="").generate(
        "偏头痛是什么？", DOCUMENTS[:5], mode="api"
    )
    invalid = LLMGenerator(
        api_key="test-key",
        post=lambda *args, **kwargs: FakeResponse(content="not-json"),
    ).generate("偏头痛是什么？", DOCUMENTS[:5], mode="api")
    local = LLMGenerator(api_key="test-key").generate(
        "偏头痛是什么？", DOCUMENTS[:5], mode="local"
    )

    assert missing["answer_mode_used"] == "baseline"
    assert "未配置" in missing["fallback_reason"]
    assert len(missing["evidence"]) == 5
    assert [item["citation_id"] for item in missing["evidence"]] == [1, 2, 3, 4, 5]
    assert invalid["answer_mode_used"] == "baseline"
    assert "合法 JSON" in invalid["fallback_reason"]
    assert local["answer_mode_used"] == "baseline"
    assert "预留接口" in local["fallback_reason"]


def test_timeout_and_server_error_retry_once():
    timeout_post = RecordingPost([requests.Timeout(), FakeResponse()])
    server_post = RecordingPost([FakeResponse(status_code=500), FakeResponse()])

    timeout_result = LLMGenerator(api_key="key", post=timeout_post).generate(
        "偏头痛是什么？", DOCUMENTS[:5], mode="api"
    )
    server_result = LLMGenerator(api_key="key", post=server_post).generate(
        "偏头痛是什么？", DOCUMENTS[:5], mode="api"
    )

    assert timeout_result["answer_mode_used"] == "api"
    assert server_result["answer_mode_used"] == "api"
    assert len(timeout_post.calls) == 2
    assert len(server_post.calls) == 2


def test_answer_without_valid_citation_falls_back():
    response = FakeResponse(
        content={
            "summary": "存在明确答案",
            "explanation": "但没有有效引用。",
            "citations": [99],
            "safety_notice": "",
        }
    )
    result = LLMGenerator(
        api_key="key", post=lambda *args, **kwargs: response
    ).generate("偏头痛是什么？", DOCUMENTS[:5], mode="api")

    assert result["answer_mode_used"] == "baseline"
    assert "没有有效引用" in result["fallback_reason"]


def test_answer_with_out_of_range_inline_reference_falls_back():
    response = FakeResponse(
        content={
            "summary": "依据[1]可以回答。",
            "explanation": "但这里伪造了[9]。",
            "citations": [1],
            "safety_notice": "",
        }
    )
    result = LLMGenerator(
        api_key="key", post=lambda *args, **kwargs: response
    ).generate("偏头痛是什么？", DOCUMENTS[:5], mode="api")

    assert result["answer_mode_used"] == "baseline"
    assert "越界引用编号" in result["fallback_reason"]


def test_empty_api_answer_falls_back():
    response = FakeResponse(
        content={
            "summary": "",
            "explanation": "",
            "citations": [],
            "safety_notice": "",
        }
    )
    result = LLMGenerator(
        api_key="key", post=lambda *args, **kwargs: response
    ).generate("偏头痛是什么？", DOCUMENTS[:5], mode="api")

    assert result["answer_mode_used"] == "baseline"
    assert "简明回答为空" in result["fallback_reason"]


def test_treatment_advice_is_framed_as_literature_and_has_safety_notice():
    response = FakeResponse(
        content={
            "question_type": "knowledge",
            "summary": "文献记载相关治疗方向。",
            "explanation": "依据文献[1]。",
            "citations": [1],
            "safety_notice": "",
        }
    )
    result = LLMGenerator(
        api_key="key", post=lambda *args, **kwargs: response
    ).generate("偏头痛怎么办？", DOCUMENTS[:5], mode="api")

    assert result["structured_answer"]["summary"].startswith("文献记载")
    assert result["safety_notice"] == SAFETY_NOTICE


def test_pipeline_api_mode_always_retrieves_top_five():
    retriever = RecordingRetriever()
    generator = LLMGenerator(
        baseline_generator=RAGGenerator(),
        api_key="key",
        post=lambda *args, **kwargs: FakeResponse(),
    )
    pipeline = TCMQAPipeline(retriever=retriever, llm_generator=generator)

    result = pipeline.answer(
        "偏头痛是什么？", mode="rag", answer_mode="api", top_k=1
    )

    assert retriever.top_ks == [5]
    assert result["answer_mode_used"] == "api"
    assert len(result["evidence"]) == 5
    assert [item["citation_id"] for item in result["evidence"]] == [1, 2, 3, 4, 5]
    references = [int(value) for value in re.findall(r"\[(\d+)\]", result["answer"])]
    assert all(1 <= value <= len(result["evidence"]) for value in references)


def test_no_answer_with_inline_citations_keeps_prompt_evidence():
    response = FakeResponse(
        content={
            "question_type": "personal_symptom",
            "concise_answer": "当前文献中未明确提及",
            "literature_basis": "片段[1]与[3]没有直接回答该问题。",
            "possible_directions": "当前证据不足。",
            "uncertainty_reason": "缺少同时描述两个症状的文献。",
            "citations": [],
            "safety_notice": "",
        }
    )
    result = LLMGenerator(
        api_key="key", post=lambda *args, **kwargs: response
    ).generate("我头痛还恶心可能是什么问题？", DOCUMENTS[:5], mode="api")

    assert result["answer_mode_used"] == "api"
    assert len(result["evidence"]) == 5
    assert result["evidence"][0]["citation_id"] == 1
    assert result["evidence"][2]["citation_id"] == 3


def test_empty_evidence_never_calls_api_or_allows_fake_citations():
    post = RecordingPost([FakeResponse()])
    result = LLMGenerator(api_key="key", post=post).generate(
        "没有依据的问题", [], mode="api"
    )

    assert result["answer_mode_used"] == "baseline"
    assert result["evidence"] == []
    assert result["structured_answer"]["citations"] == []
    assert post.calls == []


def test_pipeline_api_fallback_keeps_numbered_top_five_evidence():
    retriever = RecordingRetriever()
    pipeline = TCMQAPipeline(
        retriever=retriever,
        llm_generator=LLMGenerator(api_key=""),
    )

    result = pipeline.answer(
        "我头痛还恶心可能是什么问题？",
        mode="rag",
        answer_mode="api",
        top_k=1,
    )

    assert result["answer_mode_requested"] == "api"
    assert result["answer_mode_used"] == "baseline"
    assert len(result["evidence"]) == 5
    assert [item["citation_id"] for item in result["evidence"]] == [1, 2, 3, 4, 5]


def test_prompt_and_page_use_same_numbered_evidence():
    generator = LLMGenerator(api_key="key")
    evidence = generator.prepare_evidence(DOCUMENTS[:3])
    messages = generator.build_messages("测试问题", evidence)
    prompt = messages[1]["content"]
    page_rows = evidence_display_items(evidence)

    assert "[1]\ntitle: 文献1\nsource_type: teacher_qa\ncontent:" in prompt
    assert "[2]\ntitle: 文献2\nsource_type: teacher_qa\ncontent:" in prompt
    assert [item["citation_id"] for item in page_rows] == [1, 2, 3]
    assert [item["chunk_id"] for item in page_rows] == [
        "chunk_1",
        "chunk_2",
        "chunk_3",
    ]


def test_reader_result_is_added_to_llm_prompt():
    generator = LLMGenerator(api_key="key")
    evidence = generator.prepare_evidence(DOCUMENTS[:2])
    messages = generator.build_messages(
        "四君子汤由哪些药物组成？",
        evidence,
        reader_result={
            "reader_used": True,
            "reader_answer": "人参、白术、茯苓、甘草",
            "reader_confidence": 0.91,
            "reader_source_chunk_id": "chunk_reader",
            "reader_source_title": "Reader 来源",
            "reader_source_content": "四君子汤由人参、白术、茯苓、甘草组成。",
        },
    )
    prompt = messages[1]["content"]

    assert "Reader 抽取结果" in prompt
    assert "answer: 人参、白术、茯苓、甘草" in prompt
    assert "confidence: 0.91" in prompt
    assert "source_chunk_id: chunk_reader" in prompt
    assert "[1]\ntitle: 文献1" in prompt


def test_question_type_classification_priority():
    assert LLMGenerator.classify_question("道地药材是什么意思？") == "knowledge"
    assert (
        LLMGenerator.classify_question("《黄帝内经》里如何解释五行相胜？")
        == "classical"
    )
    assert (
        LLMGenerator.classify_question("我头痛还恶心可能是什么问题？")
        == "personal_symptom"
    )
    assert LLMGenerator.classify_question("吴茱萸汤出自哪里？") == "knowledge"


def test_type_specific_prompt_schemas():
    generator = LLMGenerator(api_key="key")
    evidence = generator.prepare_evidence(DOCUMENTS[:2])

    knowledge = generator.build_messages("道地药材是什么？", evidence)[1]["content"]
    classical = generator.build_messages(
        "《黄帝内经》里如何解释五行相胜？", evidence
    )[1]["content"]
    symptom = generator.build_messages(
        "我头痛还恶心可能是什么问题？", evidence
    )[1]["content"]

    assert '"summary":"简明回答"' in knowledge
    assert '"original_meaning":"原文含义"' in classical
    assert '"modern_explanation":"现代解释"' in classical
    assert '"possible_directions":"可能相关方向"' in symptom
    assert '"uncertainty_reason":"不能确定的原因"' in symptom


def test_any_question_type_with_specific_dosage_falls_back():
    response = FakeResponse(
        content={
            "question_type": "knowledge",
            "summary": "文献记载每次服用10克。",
            "explanation": "来自文献[1]。",
            "citations": [1],
            "safety_notice": "",
        }
    )
    result = LLMGenerator(
        api_key="key", post=lambda *args, **kwargs: response
    ).generate("某方如何使用？", DOCUMENTS[:5], mode="api")

    assert result["answer_mode_used"] == "baseline"
    assert "具体用药剂量" in result["fallback_reason"]


def test_page_sections_follow_question_type():
    assert structured_answer_sections(
        {
            "question_type": "classical",
            "original_meaning": "原意",
            "modern_explanation": "白话解释",
        }
    ) == [("原文含义", "原意"), ("现代解释", "白话解释")]
    symptom_sections = structured_answer_sections(
        {
            "question_type": "personal_symptom",
            "concise_answer": "不能确定",
            "literature_basis": "文献依据",
            "possible_directions": "相关方向",
            "uncertainty_reason": "信息不足",
        }
    )
    assert [label for label, _ in symptom_sections] == [
        "简明回答",
        "文献依据",
        "可能相关方向",
        "不能确定的原因",
    ]
