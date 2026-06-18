"""General-purpose helpers for JSON files, identifiers, and text."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any


QUERY_ALIASES = (
    ("偏头疼", "偏头痛"),
    ("头疼", "头痛"),
    ("牙疼", "牙痛"),
    ("胃疼", "胃痛"),
    ("肚子疼", "腹痛"),
    ("拉肚子", "腹泻"),
    ("上火", "内热"),
)

QUERY_STOP_PHRASES = (
    "我",
    "请问",
    "想问",
    "有可能",
    "可能",
    "怎么办",
    "怎么治",
    "如何治疗",
    "如何处理",
    "什么类型",
    "什么病",
    "什么",
    "哪些",
    "为何",
    "为什么",
    "是否",
    "主要",
    "这是",
    "这个",
    "了",
)


def read_json(path: Path | str) -> Any:
    """Read a UTF-8 JSON file."""

    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(data: Any, path: Path | str) -> None:
    """Write JSON data with readable UTF-8 formatting."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def stable_id(prefix: str, value: str, length: int = 12) -> str:
    """Build a deterministic identifier from a string."""

    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def normalize_for_match(text: str) -> str:
    """Remove punctuation and whitespace for simple Chinese answer matching."""

    return re.sub(r"[\W_]+", "", str(text).lower(), flags=re.UNICODE)


def normalize_query_terms(text: str) -> str:
    """Normalize common spoken symptom terms and remove question filler phrases."""

    normalized = normalize_for_match(text)
    for source, target in QUERY_ALIASES:
        normalized = normalized.replace(source, target)
    for phrase in QUERY_STOP_PHRASES:
        normalized = normalized.replace(phrase, "")
    return normalized


def character_ngrams(text: str, sizes: tuple[int, ...] = (2, 3)) -> set[str]:
    """Return character n-grams for lightweight Chinese lexical matching."""

    normalized = normalize_for_match(text)
    grams: set[str] = set()
    for size in sizes:
        if len(normalized) < size:
            continue
        grams.update(
            normalized[index : index + size]
            for index in range(len(normalized) - size + 1)
        )
    if not grams and normalized:
        grams.add(normalized)
    return grams


def lexical_overlap_score(query: str, text: str) -> float:
    """Score query coverage in text using normalized Chinese character n-grams."""

    normalized_query = normalize_query_terms(query)
    query_grams = character_ngrams(normalized_query)
    if not query_grams:
        return 0.0
    text_grams = character_ngrams(text)
    matched = len(query_grams.intersection(text_grams))
    # Coverage is primary; the logarithmic precision term reduces very long-text bias.
    coverage = matched / len(query_grams)
    precision = matched / max(len(text_grams), 1)
    return min(1.0, coverage * 0.9 + math.sqrt(precision) * 0.1)


def ensure_positive_int(value: int, name: str) -> int:
    """Validate and return a positive integer."""

    if value <= 0:
        raise ValueError(f"{name} 必须大于 0")
    return value
