"""Tests for Reader error analysis rules."""

from __future__ import annotations

from src.reader_error_analysis import (
    classify_error_type,
    classify_question_type,
    confidence_bucket,
    match_features,
    normalize_answer_zh,
    reader_status,
)


def test_normalize_and_contains_match_for_boundary_variants():
    features = match_features("“君、臣、佐、使”的组方形式。", "君、臣、佐、使")

    assert normalize_answer_zh("“君、臣、佐、使”") == "君臣佐使"
    assert features["contains_match"] == 1.0
    assert features["gold_in_prediction"] == 1.0
    assert features["normalized_EM"] == 0.0


def test_question_type_and_error_classification():
    assert classify_question_type("四君子汤由哪些药物组成？") == "short_answer"
    assert classify_question_type("香蕉的功效有哪些？") == "long_explanation"
    assert classify_question_type("孕妇能不能吃某药？") == "medical_safety"

    assert (
        classify_error_type("测试", "其", "完整答案", 0.0, False, False)
        == "invalid_or_too_short"
    )
    assert (
        classify_error_type("测试", "君臣佐使的组方形式", "君臣佐使", 0.8, True, False)
        == "boundary_too_wide_semantically_correct"
    )


def test_confidence_bucket_and_reader_status():
    assert confidence_bucket(0.2) == "confidence >= 0.15"
    assert confidence_bucket(0.03) == "0.01 <= confidence < 0.05"
    assert reader_status(0.2, "人参白术", "四君子汤由哪些药物组成？") == "high_confidence"
    assert (
        reader_status(0.2, "人参白术", "香蕉的功效有哪些？")
        == "weak_candidate"
    )
    assert reader_status(0.5, "其", "四君子汤由哪些药物组成？") == "hidden_or_reference_only"
