"""Tests for building extractive Reader training data."""

from __future__ import annotations

import json

from src.reader_dataset import prepare_reader_data


def _sample(index: int, doc_id: str | None = None) -> dict[str, object]:
    answer = f"答案{index}"
    return {
        "sample_id": f"sample_{index}",
        "question": f"问题{index}？",
        "context": f"这里是上下文，明确包含{answer}，用于定位答案。",
        "answer": answer,
        "answer_in_context": True,
        "relevant_doc_id": doc_id or f"doc_{index}",
        "source": "unit_test",
    }


def test_prepare_reader_data_builds_splits_and_stats(tmp_path):
    """answer_start should be computed and invalid samples filtered."""

    samples = [_sample(index) for index in range(10)]
    samples.append(_sample(100, doc_id="shared_doc"))
    samples.append(_sample(101, doc_id="shared_doc"))
    samples.append(
        {
            "sample_id": "not_in_context",
            "question": "无法匹配？",
            "context": "这里没有标准答案。",
            "answer": "不存在的答案",
            "answer_in_context": True,
            "relevant_doc_id": "bad_doc",
        }
    )
    samples.append(
        {
            "sample_id": "disabled",
            "question": "不用于训练？",
            "context": "答案在上下文中。",
            "answer": "答案",
            "answer_in_context": False,
            "relevant_doc_id": "disabled_doc",
        }
    )
    qa_path = tmp_path / "qa_samples.json"
    qa_path.write_text(json.dumps(samples, ensure_ascii=False), encoding="utf-8")

    stats = prepare_reader_data(qa_path, tmp_path / "reader", seed=42)

    assert stats["raw_sample_count"] == 14
    assert stats["answer_in_context_count"] == 13
    assert stats["matched_answer_start_count"] == 12
    assert stats["filtered_count"] == 2
    assert stats["train_count"] + stats["dev_count"] + stats["test_count"] == 12
    assert stats["seed"] == 42

    splits = {
        split: json.loads((tmp_path / "reader" / f"{split}.json").read_text(encoding="utf-8"))
        for split in ("train", "dev", "test")
    }
    assert all(isinstance(items, list) for items in splits.values())
    assert (tmp_path / "reader" / "reader_data_stats.json").exists()

    all_examples = [example for items in splits.values() for example in items]
    first = next(example for example in all_examples if example["id"] == "sample_0")
    expected_start = first["context"].find(first["answers"]["text"][0])
    assert first["answers"]["answer_start"] == [expected_start]

    docs_by_split = {
        split: {example["doc_id"] for example in items}
        for split, items in splits.items()
    }
    assert docs_by_split["train"].isdisjoint(docs_by_split["dev"])
    assert docs_by_split["train"].isdisjoint(docs_by_split["test"])
    assert docs_by_split["dev"].isdisjoint(docs_by_split["test"])
