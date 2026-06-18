"""Presentation helpers shared by the Streamlit page and tests."""

from __future__ import annotations

from typing import Any


def evidence_display_items(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return evidence rows with stable citation IDs for page rendering."""

    rows: list[dict[str, Any]] = []
    for index, item in enumerate(evidence, start=1):
        row = dict(item)
        row["citation_id"] = int(row.get("citation_id", index))
        rows.append(row)
    return rows


def structured_answer_sections(
    structured: dict[str, Any], fallback_answer: str = ""
) -> list[tuple[str, str]]:
    """Return type-specific answer sections for Streamlit rendering."""

    question_type = structured.get("question_type", "knowledge")
    if question_type == "classical":
        fields = (
            ("原文含义", structured.get("original_meaning", "")),
            ("现代解释", structured.get("modern_explanation", "")),
        )
    elif question_type == "personal_symptom":
        fields = (
            ("简明回答", structured.get("concise_answer", "")),
            ("文献依据", structured.get("literature_basis", "")),
            ("可能相关方向", structured.get("possible_directions", "")),
            ("不能确定的原因", structured.get("uncertainty_reason", "")),
        )
    else:
        fields = (
            ("简明回答", structured.get("summary", "") or fallback_answer),
            ("依据解释", structured.get("explanation", "")),
        )
    return [(label, str(value)) for label, value in fields if str(value).strip()]
