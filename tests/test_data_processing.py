"""Tests for raw data loading, cleaning, and splitting."""

from __future__ import annotations

import json

from src.data_loader import load_documents, load_qa_samples
from src.preprocess import clean_text, preprocess_documents
from src.splitter import split_documents, split_text


def test_load_supported_files_and_skip_invalid(tmp_path):
    (tmp_path / "a.txt").write_text("四君子汤主治脾胃气虚证。", encoding="utf-8")
    (tmp_path / "b.csv").write_text(
        "title,content\n方剂资料,白术具有健脾作用。\n", encoding="utf-8"
    )
    (tmp_path / "c.json").write_text(
        json.dumps([{"标题": "药材资料", "正文": "茯苓可利水渗湿。"}], ensure_ascii=False),
        encoding="utf-8",
    )
    (tmp_path / "d.jsonl").write_text(
        '{"title":"证候资料","text":"气虚可见气短乏力。"}\nnot-json\n',
        encoding="utf-8",
    )
    (tmp_path / "broken.json").write_text("{broken", encoding="utf-8")
    (tmp_path / "import_manifest.json").write_text('{"document_count": 4}', encoding="utf-8")

    documents = load_documents(tmp_path)

    assert len(documents) == 4
    assert all(
        set(document) == {"doc_id", "title", "content", "source", "source_type"}
        for document in documents
    )
    assert all(document["source_type"] == "modern_tcm" for document in documents)
    assert any("四君子汤" in document["content"] for document in documents)


def test_extract_embedded_qa_samples(tmp_path):
    raw = [
        {
            "id": 1240,
            "text": "四君子汤主治脾胃气虚证。",
            "annotations": [{"Q": "四君子汤主治什么证候？", "A": "脾胃气虚证"}],
        }
    ]
    (tmp_path / "qa.json").write_text(
        json.dumps(raw, ensure_ascii=False), encoding="utf-8"
    )
    output = tmp_path / "qa_samples.json"

    samples = load_qa_samples(tmp_path, output)

    assert output.exists()
    assert samples[0]["question"] == "四君子汤主治什么证候？"
    assert samples[0]["relevant_doc_id"] == "1240"
    assert samples[0]["answer_in_context"] is True


def test_clean_text_preserves_terms_and_removes_layout_noise(tmp_path):
    text = '"\n  1  \n四君子汤,  由人参、白术组成!!!\\n主治脾胃气虚证。\n- 2 -"'
    cleaned = clean_text(text)

    assert "四君子汤" in cleaned
    assert "脾胃气虚证" in cleaned
    assert "\n1\n" not in f"\n{cleaned}\n"
    assert "- 2 -" not in cleaned
    assert "，" in cleaned
    assert "！！！" not in cleaned
    assert "\\n" not in cleaned
    assert not cleaned.startswith('"')

    output = tmp_path / "processed" / "documents.json"
    result = preprocess_documents(
        [{"doc_id": "doc_1", "title": "测试", "content": text, "source": "a.txt"}],
        output,
    )
    assert output.exists()
    assert len(result) == 1


def test_split_text_respects_size_and_overlap():
    text = "甲" * 140
    chunks = split_text(text, chunk_size=50, chunk_overlap=10)

    assert len(chunks) > 1
    assert all(len(chunk) <= 50 for chunk in chunks)
    assert chunks[0][-10:] == chunks[1][:10]


def test_split_documents_keeps_metadata(tmp_path):
    documents = [
        {
            "doc_id": "doc_1",
            "title": "测试文档",
            "content": "第一段。" * 30,
            "source": "test.txt",
        }
    ]
    output = tmp_path / "chunks.json"
    chunks = split_documents(documents, chunk_size=50, chunk_overlap=10, output_path=output)

    assert output.exists()
    assert len(chunks) > 1
    assert chunks[0]["chunk_id"] == "doc_1_chunk_0001"
    assert chunks[0]["source"] == "test.txt"
    assert chunks[0]["source_type"] == "modern_tcm"
