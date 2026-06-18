"""Session state helpers for the Streamlit UI."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from src.config import DEFAULT_SETTINGS


PAGE_BY_LABEL = {
    "智能问答": "qa",
    "历史记录": "history",
    "知识库": "knowledge",
    "数据统计": "stats",
    "系统设置": "settings",
}

LABEL_BY_PAGE = {value: key for key, value in PAGE_BY_LABEL.items()}

DEFAULT_SEARCH_SCOPE = "全部"
DEFAULT_ANSWER_MODE = "LLM 综合回答"


def init_session_state() -> None:
    """Initialize all UI state used by buttons and pages."""

    defaults: dict[str, Any] = {
        "current_page": "qa",
        "nav_choice": "智能问答",
        "question": "",
        "last_result": None,
        "history": [],
        "favorites": [],
        "feedbacks": [],
        "expanded_evidence": {},
        "answer_copy_visible": False,
        "feedback_visible": False,
        "top_k": DEFAULT_SETTINGS.top_k,
        "score_threshold": float(DEFAULT_SETTINGS.score_threshold),
        "search_scope": DEFAULT_SEARCH_SCOPE,
        "use_reranker": bool(DEFAULT_SETTINGS.reranker_enabled),
        "answer_mode": DEFAULT_ANSWER_MODE,
        "show_full_evidence": False,
        "pending_reset_settings": False,
        "nav_sync_target": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def apply_pending_reset() -> None:
    """Apply reset requests before widgets with matching keys are rendered."""

    if not st.session_state.get("pending_reset_settings"):
        return
    st.session_state.top_k = DEFAULT_SETTINGS.top_k
    st.session_state.score_threshold = float(DEFAULT_SETTINGS.score_threshold)
    st.session_state.search_scope = DEFAULT_SEARCH_SCOPE
    st.session_state.use_reranker = True
    st.session_state.answer_mode = DEFAULT_ANSWER_MODE
    st.session_state.show_full_evidence = False
    st.session_state.pending_reset_settings = False


def request_reset_settings() -> None:
    """Schedule default settings restoration and rerun the page."""

    st.session_state.pending_reset_settings = True
    st.toast("已恢复默认设置")
    st.rerun()


def sync_navigation_state() -> None:
    """Apply programmatic navigation requests before the radio is rendered."""

    target = st.session_state.get("nav_sync_target")
    if not target:
        return
    st.session_state.current_page = target
    st.session_state.nav_choice = LABEL_BY_PAGE.get(target, "智能问答")
    st.session_state.nav_sync_target = None


def add_history_item(question: str, result: dict[str, Any]) -> None:
    """Persist the latest QA result in session history."""

    history = list(st.session_state.get("history", []))
    history.insert(
        0,
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "question": question,
            "answer": str(result.get("answer", "")),
            "latency": float(result.get("latency", 0.0)),
            "mode": str(result.get("answer_mode_used") or result.get("mode", "")),
            "result": result,
        },
    )
    st.session_state.history = history[:50]


def add_favorite(question: str, result: dict[str, Any]) -> bool:
    """Add a favorite if it is not already present."""

    favorites = list(st.session_state.get("favorites", []))
    answer = str(result.get("answer", ""))
    if any(item.get("question") == question and item.get("answer") == answer for item in favorites):
        return False
    favorites.insert(
        0,
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "question": question,
            "answer": answer,
            "evidence": result.get("evidence", []),
        },
    )
    st.session_state.favorites = favorites[:50]
    return True


def add_feedback(
    question: str,
    result: dict[str, Any] | None,
    rating: int,
    feedback_type: str,
    content: str,
) -> None:
    """Store feedback in session state."""

    feedbacks = list(st.session_state.get("feedbacks", []))
    feedbacks.insert(
        0,
        {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "question": question,
            "answer": str((result or {}).get("answer", "")),
            "rating": int(rating),
            "type": feedback_type,
            "content": content,
        },
    )
    st.session_state.feedbacks = feedbacks[:100]


def toggle_evidence(chunk_id: str) -> None:
    """Toggle an evidence card's expanded state."""

    expanded = dict(st.session_state.get("expanded_evidence", {}))
    expanded[chunk_id] = not expanded.get(chunk_id, False)
    st.session_state.expanded_evidence = expanded
