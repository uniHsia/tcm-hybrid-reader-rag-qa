"""Reader evaluation helpers and error analysis rules.

These utilities are intentionally rule based. They are not meant to replace
manual review, but they make Reader metrics more interpretable than strict EM
alone for Chinese TCM QA data.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any


PUNCTUATION_PATTERN = re.compile(
    r"[\s\u3000，。！？；：、“”‘’（）《》【】〔〕〈〉—…·,.!?;:\"'()\[\]{}<>/\\|`~@#$%^&*_+=-]+"
)
INVALID_FRAGMENTS = {
    "",
    "其",
    "由",
    "1",
    "一",
    "。",
    "，",
    ",",
    ".",
    "的",
    "是",
    "了",
    "和",
    "及",
    "与",
}

SHORT_ANSWER_MARKERS = (
    "是什么",
    "由哪些组成",
    "组成是什么",
    "主要组成",
    "主治什么",
    "功效是什么",
    "原则是什么",
    "基本结构是什么",
    "出自哪里",
    "属于什么",
    "哪些药物",
    "什么证候",
    "什么病机",
    "什么方",
    "哪一类",
)
LONG_EXPLANATION_MARKERS = (
    "为什么",
    "有哪些",
    "如何",
    "怎么",
    "怎么办",
    "怎样",
    "原因",
    "机制",
    "表现有哪些",
    "方法有哪些",
    "功效有哪些",
    "调理",
    "治疗方法",
    "好处",
)
MEDICAL_SAFETY_MARKERS = (
    "我应该",
    "能不能吃",
    "怎么治疗",
    "用药",
    "剂量",
    "风险",
    "注意事项",
    "孕妇",
    "儿童",
    "老人",
    "心脏病",
    "安眠药",
    "前列腺",
    "高血压",
)
CONFIDENCE_BUCKETS = (
    ("confidence >= 0.15", 0.15, None),
    ("0.05 <= confidence < 0.15", 0.05, 0.15),
    ("0.01 <= confidence < 0.05", 0.01, 0.05),
    ("confidence < 0.01", None, 0.01),
)


def normalize_answer_zh(text: str) -> str:
    """Normalize Chinese answer text for lenient matching."""

    normalized = unicodedata.normalize("NFKC", str(text or "")).lower()
    return PUNCTUATION_PATTERN.sub("", normalized)


def is_invalid_prediction(text: str) -> bool:
    """Return True for useless extremely short Reader spans."""

    normalized = normalize_answer_zh(text)
    return len(normalized) <= 1 or normalized in INVALID_FRAGMENTS


def classify_question_type(question: str) -> str:
    """Classify a question into Reader-friendly or generation-friendly groups."""

    text = str(question or "").strip()
    if any(marker in text for marker in MEDICAL_SAFETY_MARKERS):
        return "medical_safety"
    if any(marker in text for marker in LONG_EXPLANATION_MARKERS):
        return "long_explanation"
    if any(marker in text for marker in SHORT_ANSWER_MARKERS):
        return "short_answer"
    return "short_answer" if len(text) <= 18 and "？" in text else "other"


def is_reader_friendly_question(question: str) -> bool:
    """Whether the question should trust an extractive Reader more."""

    return classify_question_type(question) == "short_answer"


def answer_length_bucket(gold_norm: str) -> str:
    """Bucket expected answer lengths for stratified metrics."""

    length = len(gold_norm)
    if length <= 20:
        return "short"
    if length <= 80:
        return "medium"
    return "long"


def confidence_bucket(confidence: float) -> str:
    """Bucket Reader confidence for calibration analysis."""

    value = float(confidence or 0.0)
    for label, lower, upper in CONFIDENCE_BUCKETS:
        if lower is not None and value < lower:
            continue
        if upper is not None and value >= upper:
            continue
        return label
    return "confidence < 0.01"


def char_prf(prediction: str, answer: str) -> tuple[float, float, float]:
    """Compute character-level precision, recall, and F1."""

    predicted = normalize_answer_zh(prediction)
    expected = normalize_answer_zh(answer)
    if not predicted or not expected:
        value = float(predicted == expected)
        return value, value, value
    predicted_counts = Counter(predicted)
    expected_counts = Counter(expected)
    common = sum(
        min(predicted_counts.get(char, 0), expected_counts.get(char, 0))
        for char in predicted_counts
    )
    if common == 0:
        return 0.0, 0.0, 0.0
    precision = common / sum(predicted_counts.values())
    recall = common / sum(expected_counts.values())
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def match_features(prediction: str, expected: str) -> dict[str, Any]:
    """Compute normalized match features for one prediction."""

    pred_norm = normalize_answer_zh(prediction)
    gold_norm = normalize_answer_zh(expected)
    precision, recall, f1 = char_prf(prediction, expected)
    valid_pred = not is_invalid_prediction(prediction)
    gold_in_prediction = bool(valid_pred and gold_norm and gold_norm in pred_norm)
    prediction_in_gold = bool(valid_pred and pred_norm and pred_norm in gold_norm and len(pred_norm) > 2)
    contains_match = gold_in_prediction or prediction_in_gold
    length_ratio = len(pred_norm) / len(gold_norm) if gold_norm else 0.0
    return {
        "pred_norm": pred_norm,
        "gold_norm": gold_norm,
        "EM": float(str(prediction) == str(expected)),
        "normalized_EM": float(pred_norm == gold_norm),
        "char_precision": precision,
        "char_recall": recall,
        "char_F1": f1,
        "gold_in_prediction": float(gold_in_prediction),
        "prediction_in_gold": float(prediction_in_gold),
        "contains_match": float(contains_match),
        "length_ratio": length_ratio,
        "is_invalid_prediction": valid_pred is False,
    }


def classify_error_type(
    question: str,
    prediction: str,
    expected: str,
    char_f1: float,
    contains_match: bool,
    normalized_em: bool,
) -> str:
    """Assign one interpretable error category."""

    pred_norm = normalize_answer_zh(prediction)
    gold_norm = normalize_answer_zh(expected)
    length_ratio = len(pred_norm) / len(gold_norm) if gold_norm else 0.0
    question_type = classify_question_type(question)

    if normalized_em:
        return "exact_or_normalized_match"
    if is_invalid_prediction(prediction):
        return "invalid_or_too_short"
    if gold_norm and gold_norm in pred_norm and len(pred_norm) > len(gold_norm):
        return "boundary_too_wide_semantically_correct"
    if pred_norm and pred_norm in gold_norm and length_ratio >= 0.5:
        return "boundary_too_narrow_partial_correct"
    if len(gold_norm) >= 50 and len(pred_norm) < len(gold_norm) * 0.5:
        return "long_answer_truncated"
    if question_type in {"long_explanation", "medical_safety"} and length_ratio < 0.6:
        return "long_answer_truncated"
    if (not normalized_em) and (char_f1 >= 0.6 or contains_match):
        return "possibly_correct_but_em_mismatch"
    if char_f1 < 0.2 and not contains_match:
        return "semantic_drift_or_wrong"
    return "partial_or_boundary_error"


def reader_status(confidence: float, answer: str, question: str) -> str:
    """Map Reader confidence and question type to display status."""

    if is_invalid_prediction(answer):
        return "hidden_or_reference_only"
    qtype = classify_question_type(question)
    value = float(confidence or 0.0)
    if qtype != "short_answer":
        return "weak_candidate" if value >= 0.01 else "hidden_or_reference_only"
    if value >= 0.15:
        return "high_confidence"
    if value >= 0.01:
        return "weak_candidate"
    return "hidden_or_reference_only"


def mean(values: list[float]) -> float:
    """Rounded mean helper."""

    return round(sum(values) / len(values), 6) if values else 0.0


def aggregate_metrics(records: list[dict[str, Any]], group_key: str) -> dict[str, dict[str, Any]]:
    """Aggregate core Reader metrics by one record key."""

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(record.get(group_key, "unknown"))].append(record)
    output: dict[str, dict[str, Any]] = {}
    for key, items in groups.items():
        output[key] = {
            "sample_count": len(items),
            "EM": mean([float(item["EM"]) for item in items]),
            "normalized_EM": mean([float(item["normalized_EM"]) for item in items]),
            "contains_match": mean([float(item["contains_match"]) for item in items]),
            "character_precision": mean([float(item["char_precision"]) for item in items]),
            "character_recall": mean([float(item["char_recall"]) for item in items]),
            "character_F1": mean([float(item["char_F1"]) for item in items]),
            "average_confidence": mean([float(item.get("confidence") or 0.0) for item in items]),
            "average_expected_length": mean([float(len(str(item.get("gold_norm") or ""))) for item in items]),
            "average_prediction_length": mean([float(len(str(item.get("pred_norm") or ""))) for item in items]),
        }
    return output
