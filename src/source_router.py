"""Source classification, retrieval scopes, and query-aware routing."""

from __future__ import annotations

from typing import Any


VALID_SOURCE_TYPES = frozenset(
    {"teacher_qa", "classical_tcm", "modern_tcm", "public_medical"}
)

SEARCH_SCOPE_TYPES = {
    "all": VALID_SOURCE_TYPES,
    "teacher": frozenset({"teacher_qa"}),
    "classical": frozenset({"classical_tcm"}),
    "modern": frozenset({"modern_tcm", "public_medical"}),
}

SEARCH_SCOPE_ALIASES = {
    "全部": "all",
    "老师问答数据": "teacher",
    "古籍原文": "classical",
    "现代资料": "modern",
}


def infer_source_type(
    source: str = "",
    doc_id: str = "",
    title: str = "",
    explicit: str | None = None,
    raw_path: str = "",
) -> str:
    """Infer a stable source type from explicit metadata and known source patterns."""

    normalized_explicit = str(explicit or "").strip().lower()
    if normalized_explicit in VALID_SOURCE_TYPES:
        return normalized_explicit

    combined = " ".join((str(source), str(doc_id), str(title), str(raw_path))).lower()
    if "中医问答系统" in combined:
        return "teacher_qa"
    if (
        "classical_tcm_canon" in combined
        or "classical-tcm-canon" in combined
        or str(doc_id).startswith("canon-")
    ):
        return "classical_tcm"
    if "public_medical" in combined or "public-medical" in combined:
        return "public_medical"
    return "modern_tcm"


def ensure_source_type(item: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow copy with a valid source_type field."""

    normalized = dict(item)
    normalized["source_type"] = infer_source_type(
        source=str(normalized.get("source", "")),
        doc_id=str(normalized.get("doc_id", "")),
        title=str(normalized.get("title", "")),
        explicit=str(normalized.get("source_type", "")),
    )
    return normalized


def normalize_search_scope(scope: str | None) -> str:
    """Normalize Chinese labels and internal names to a supported search scope."""

    normalized = str(scope or "all").strip()
    normalized = SEARCH_SCOPE_ALIASES.get(normalized, normalized.lower())
    if normalized not in SEARCH_SCOPE_TYPES:
        raise ValueError(f"不支持的检索范围: {scope}")
    return normalized


def allowed_source_types(scope: str | None) -> frozenset[str]:
    """Return source types allowed by a search scope."""

    return SEARCH_SCOPE_TYPES[normalize_search_scope(scope)]


def is_personal_medical_question(question: str) -> bool:
    """Return whether a question resembles personal symptom or treatment advice."""

    personal_markers = ("我", "本人", "家人", "孩子", "老人")
    advice_markers = ("怎么办", "怎么治", "可能是什么病", "吃什么药", "用什么药", "不舒服")
    symptom_markers = ("疼", "痛", "发热", "咳", "头晕", "失眠", "腹泻", "呕吐")
    return any(marker in question for marker in personal_markers) and (
        any(marker in question for marker in advice_markers)
        or any(marker in question for marker in symptom_markers)
    )


def is_medical_advice_question(question: str) -> bool:
    """Return whether a question asks for treatment, prescriptions, or self-care."""

    advice_markers = (
        "怎么办",
        "怎么治",
        "如何治疗",
        "如何处理",
        "用什么方",
        "用什么药",
        "吃什么药",
        "可以用什么",
        "可用什么",
        "治疗方法",
        "怎么缓解",
    )
    return is_personal_medical_question(question) or any(
        marker in str(question) for marker in advice_markers
    )


def routing_bonus(source_type: str, question: str, search_scope: str | None) -> float:
    """Favor modern/teacher evidence for personal questions while retaining classics."""

    if normalize_search_scope(search_scope) != "all" or not is_personal_medical_question(question):
        return 0.0
    if source_type == "teacher_qa":
        return 0.38
    if source_type in {"modern_tcm", "public_medical"}:
        return 0.35
    if source_type == "classical_tcm":
        return -0.12
    return 0.0
