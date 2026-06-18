"""Prepare extractive Reader fine-tuning data from QA samples."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import DEFAULT_SETTINGS
from .logger import LOGGER
from .utils import read_json, write_json


DEFAULT_SPLIT_RATIO = {"train": 0.8, "dev": 0.1, "test": 0.1}


def _truthy(value: Any) -> bool:
    """Normalize JSON booleans and common string flags."""

    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "是"}


def _reader_example(sample: dict[str, Any]) -> dict[str, Any] | None:
    """Convert one QA sample to a simplified SQuAD-style example."""

    if not _truthy(sample.get("answer_in_context")):
        return None

    question = str(sample.get("question", "")).strip()
    context = str(sample.get("context", "")).strip()
    answer = str(sample.get("answer", "")).strip()
    if not question or not context or not answer:
        return None

    answer_start = context.find(answer)
    if answer_start < 0:
        return None

    sample_id = str(sample.get("sample_id") or sample.get("id") or "").strip()
    doc_id = str(
        sample.get("relevant_doc_id") or sample.get("doc_id") or sample_id
    ).strip()
    return {
        "id": sample_id or f"{doc_id}_{answer_start}",
        "question": question,
        "context": context,
        "answers": {"text": [answer], "answer_start": [answer_start]},
        "doc_id": doc_id,
        "source": str(sample.get("relevant_source") or sample.get("source") or "").strip(),
    }


def build_reader_examples(samples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Reader examples and return conversion statistics."""

    answer_in_context_count = sum(
        1 for sample in samples if _truthy(sample.get("answer_in_context"))
    )
    examples = []
    for sample in samples:
        example = _reader_example(sample)
        if example is not None:
            examples.append(example)

    avg_context_length = (
        sum(len(example["context"]) for example in examples) / len(examples)
        if examples
        else 0.0
    )
    avg_answer_length = (
        sum(len(example["answers"]["text"][0]) for example in examples) / len(examples)
        if examples
        else 0.0
    )
    stats = {
        "raw_sample_count": len(samples),
        "answer_in_context_count": answer_in_context_count,
        "matched_answer_start_count": len(examples),
        "filtered_count": len(samples) - len(examples),
        "avg_context_length": round(avg_context_length, 4),
        "avg_answer_length": round(avg_answer_length, 4),
    }
    return examples, stats


def split_examples_by_doc(
    examples: list[dict[str, Any]],
    seed: int = 42,
    split_ratio: dict[str, float] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Split examples by doc_id to prevent document leakage across splits."""

    ratios = split_ratio or DEFAULT_SPLIT_RATIO
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in examples:
        group_key = str(example.get("doc_id") or example.get("id") or "").strip()
        grouped[group_key].append(example)

    groups = list(grouped.items())
    random.Random(seed).shuffle(groups)

    total = len(examples)
    train_target = total * float(ratios["train"])
    dev_target = total * float(ratios["dev"])
    splits = {"train": [], "dev": [], "test": []}

    for _, group_examples in groups:
        if len(splits["train"]) < train_target:
            target = "train"
        elif len(splits["dev"]) < dev_target:
            target = "dev"
        else:
            target = "test"
        splits[target].extend(group_examples)
    return splits


def prepare_reader_data(
    qa_samples_path: Path | str = DEFAULT_SETTINGS.qa_samples_path,
    output_dir: Path | str = DEFAULT_SETTINGS.reader_data_dir,
    seed: int = 42,
    split_ratio: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Convert QA samples into Reader train/dev/test JSON files."""

    source = Path(qa_samples_path)
    if not source.exists():
        raise FileNotFoundError(f"QA 样本文件不存在: {source}")
    payload = read_json(source)
    if not isinstance(payload, list):
        raise ValueError(f"QA 样本文件必须是 JSON 数组: {source}")

    examples, stats = build_reader_examples(
        [item for item in payload if isinstance(item, dict)]
    )
    splits = split_examples_by_doc(examples, seed=seed, split_ratio=split_ratio)

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    write_json(splits["train"], target_dir / "train.json")
    write_json(splits["dev"], target_dir / "dev.json")
    write_json(splits["test"], target_dir / "test.json")

    ratios = split_ratio or DEFAULT_SPLIT_RATIO
    stats.update(
        {
            "train_count": len(splits["train"]),
            "dev_count": len(splits["dev"]),
            "test_count": len(splits["test"]),
            "seed": seed,
            "split_ratio": ratios,
        }
    )
    write_json(stats, target_dir / "reader_data_stats.json")
    LOGGER.info(
        "Reader 数据构造完成：train=%d dev=%d test=%d 输出目录=%s",
        len(splits["train"]),
        len(splits["dev"]),
        len(splits["test"]),
        target_dir,
    )
    return stats
