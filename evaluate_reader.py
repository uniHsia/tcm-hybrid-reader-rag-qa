"""Evaluate and analyze a trained extractive Reader on prepared test data."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any

from src.config import DEFAULT_SETTINGS
from src.reader import QAReader
from src.reader_error_analysis import (
    aggregate_metrics,
    answer_length_bucket,
    classify_error_type,
    classify_question_type,
    confidence_bucket,
    match_features,
    mean,
    normalize_answer_zh,
)
from src.utils import read_json, write_json


def _answer_text(example: dict[str, Any]) -> str:
    answers = example.get("answers") or {}
    texts = answers.get("text") or []
    return str(texts[0] if texts else "")


def _error_type_outputs(records: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["error_type"] == "exact_or_normalized_match":
            continue
        groups[record["error_type"]].append(record)

    total_errors = sum(len(items) for items in groups.values())
    summary: dict[str, Any] = {}
    examples: dict[str, list[dict[str, Any]]] = {}
    for error_type, items in sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0])):
        summary[error_type] = {
            "count": len(items),
            "ratio": round(len(items) / total_errors, 6) if total_errors else 0.0,
            "average_confidence": mean([float(item.get("confidence") or 0.0) for item in items]),
            "average_gold_length": mean([float(len(str(item.get("gold_norm") or ""))) for item in items]),
            "average_pred_length": mean([float(len(str(item.get("pred_norm") or ""))) for item in items]),
        }
        examples[error_type] = [
            {
                "id": item.get("id"),
                "question": item.get("question"),
                "expected": item.get("expected"),
                "prediction": item.get("prediction"),
                "confidence": item.get("confidence"),
                "char_F1": item.get("char_F1"),
                "length_ratio": item.get("length_ratio"),
                "question_type": item.get("question_type"),
                "context": str(item.get("context", ""))[:500],
            }
            for item in items[:10]
        ]
    return summary, examples


def _confidence_bucket_metrics(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    metrics = aggregate_metrics(records, "confidence_bucket")
    ordered = {}
    for label in (
        "confidence >= 0.15",
        "0.05 <= confidence < 0.15",
        "0.01 <= confidence < 0.05",
        "confidence < 0.01",
    ):
        ordered[label] = metrics.get(
            label,
            {
                "sample_count": 0,
                "EM": 0.0,
                "normalized_EM": 0.0,
                "contains_match": 0.0,
                "character_precision": 0.0,
                "character_recall": 0.0,
                "character_F1": 0.0,
                "average_confidence": 0.0,
                "average_expected_length": 0.0,
                "average_prediction_length": 0.0,
            },
        )
    return ordered


def _markdown_report(
    summary: dict[str, Any],
    error_summary: dict[str, Any],
    question_metrics: dict[str, Any],
    length_metrics: dict[str, Any],
    confidence_metrics: dict[str, Any],
) -> str:
    lines = [
        "# Reader 错误分析报告",
        "",
        "## 总体指标",
        "",
        f"- 样本数：{summary['sample_count']}",
        f"- EM：{summary['EM']}",
        f"- normalized_EM：{summary['normalized_EM']}",
        f"- contains_match：{summary['contains_match']}",
        f"- 字符级 Precision：{summary['character_precision']}",
        f"- 字符级 Recall：{summary['character_recall']}",
        f"- 字符级 F1：{summary['character_F1']}",
        f"- 平均耗时：{summary['average_latency_seconds']} 秒/条",
        "",
        "## 错误类型",
        "",
    ]
    for error_type, metrics in error_summary.items():
        lines.append(
            f"- {error_type}: {metrics['count']} 条，占比 {metrics['ratio']}, "
            f"平均 confidence {metrics['average_confidence']}"
        )
    lines.extend(["", "## 问题类型分层", ""])
    for question_type, metrics in question_metrics.items():
        lines.append(
            f"- {question_type}: n={metrics['sample_count']}, "
            f"F1={metrics['character_F1']}, contains={metrics['contains_match']}"
        )
    lines.extend(["", "## 答案长度分层", ""])
    for bucket, metrics in length_metrics.items():
        lines.append(
            f"- {bucket}: n={metrics['sample_count']}, "
            f"F1={metrics['character_F1']}, contains={metrics['contains_match']}"
        )
    lines.extend(["", "## Confidence 分桶", ""])
    for bucket, metrics in confidence_metrics.items():
        lines.append(
            f"- {bucket}: n={metrics['sample_count']}, "
            f"EM={metrics['EM']}, F1={metrics['character_F1']}, "
            f"contains={metrics['contains_match']}"
        )
    lines.extend(
        [
            "",
            "## 解释",
            "",
            "EM 是严格边界完全匹配指标；中医问答中经常存在边界偏宽、偏窄但语义可接受的情况，"
            "因此应同时查看 normalized_EM、contains_match、字符级 F1 和错误类型分布。",
            "Reader 更适合短答案抽取型问题；长解释、总结和医疗建议问题应交给 RAG + LLM 总结。",
        ]
    )
    return "\n".join(lines) + "\n"


def evaluate_reader(
    model_dir: Path | str = DEFAULT_SETTINGS.reader_model,
    test_file: Path | str = DEFAULT_SETTINGS.reader_test_path,
    output_dir: Path | str = DEFAULT_SETTINGS.project_root / "report_assets" / "reader_eval",
    max_error_cases: int = 100,
) -> dict[str, Any]:
    """Evaluate Reader metrics, stratified metrics, and error types."""

    test_path = Path(test_file)
    payload = read_json(test_path)
    if not isinstance(payload, list):
        raise ValueError(f"测试集必须是 JSON 数组: {test_path}")

    reader = QAReader(str(model_dir))
    records: list[dict[str, Any]] = []
    latencies: list[float] = []

    for example in payload:
        if not isinstance(example, dict):
            continue
        expected = _answer_text(example)
        question = str(example.get("question", ""))
        started = perf_counter()
        result = reader.extract_answer(question, str(example.get("context", "")))
        latencies.append(perf_counter() - started)
        prediction = str(result.get("answer", ""))
        features = match_features(prediction, expected)
        qtype = classify_question_type(question)
        length_bucket = answer_length_bucket(features["gold_norm"])
        confidence = float(result.get("confidence") or 0.0)
        error_type = classify_error_type(
            question,
            prediction,
            expected,
            float(features["char_F1"]),
            bool(features["contains_match"]),
            bool(features["normalized_EM"]),
        )
        records.append(
            {
                "id": example.get("id"),
                "question": question,
                "expected": expected,
                "prediction": prediction,
                "confidence": confidence,
                "error": result.get("error"),
                "context": str(example.get("context", "")),
                "question_type": qtype,
                "answer_length_bucket": length_bucket,
                "confidence_bucket": confidence_bucket(confidence),
                "error_type": error_type,
                **features,
            }
        )

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "sample_count": len(records),
        "EM": mean([float(item["EM"]) for item in records]),
        "normalized_EM": mean([float(item["normalized_EM"]) for item in records]),
        "contains_match": mean([float(item["contains_match"]) for item in records]),
        "gold_in_prediction_rate": mean([float(item["gold_in_prediction"]) for item in records]),
        "prediction_in_gold_rate": mean([float(item["prediction_in_gold"]) for item in records]),
        "character_precision": mean([float(item["char_precision"]) for item in records]),
        "character_recall": mean([float(item["char_recall"]) for item in records]),
        "character_F1": mean([float(item["char_F1"]) for item in records]),
        "average_length_ratio": mean([float(item["length_ratio"]) for item in records]),
        "average_latency_seconds": mean(latencies),
        "model_dir": str(model_dir),
        "test_file": str(test_path),
        "normalization": "NFKC + lower + remove Chinese/English punctuation and whitespace",
    }
    error_cases = [
        {
            "id": item.get("id"),
            "question": item.get("question"),
            "expected": item.get("expected"),
            "prediction": item.get("prediction"),
            "confidence": item.get("confidence"),
            "error": item.get("error"),
            "question_type": item.get("question_type"),
            "error_type": item.get("error_type"),
            "char_F1": item.get("char_F1"),
            "contains_match": item.get("contains_match"),
            "length_ratio": item.get("length_ratio"),
            "context": str(item.get("context", ""))[:500],
        }
        for item in records
        if item["error_type"] != "exact_or_normalized_match"
    ][:max_error_cases]
    error_summary, error_examples = _error_type_outputs(records)
    question_type_metrics = aggregate_metrics(records, "question_type")
    answer_length_metrics = aggregate_metrics(records, "answer_length_bucket")
    confidence_metrics = _confidence_bucket_metrics(records)

    write_json(summary, target_dir / "reader_eval_results.json")
    write_json(error_cases, target_dir / "reader_error_cases.json")
    write_json(error_summary, target_dir / "error_type_summary.json")
    write_json(error_examples, target_dir / "error_type_examples.json")
    write_json(question_type_metrics, target_dir / "question_type_metrics.json")
    write_json(answer_length_metrics, target_dir / "answer_length_metrics.json")
    write_json(confidence_metrics, target_dir / "confidence_bucket_metrics.json")
    (target_dir / "error_analysis_report.md").write_text(
        _markdown_report(
            summary,
            error_summary,
            question_type_metrics,
            answer_length_metrics,
            confidence_metrics,
        ),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    """Parse evaluation arguments."""

    parser = argparse.ArgumentParser(description="评估抽取式 Reader 模型")
    parser.add_argument("--model_dir", type=Path, default=Path(DEFAULT_SETTINGS.reader_model))
    parser.add_argument("--test_file", type=Path, default=DEFAULT_SETTINGS.reader_test_path)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_SETTINGS.project_root / "report_assets" / "reader_eval",
    )
    return parser.parse_args()


def main() -> int:
    """Run Reader evaluation."""

    args = parse_args()
    result = evaluate_reader(args.model_dir, args.test_file, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
