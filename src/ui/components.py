"""Reusable UI helpers and cached knowledge-base data."""

from __future__ import annotations

import json
from collections import Counter
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st


SOURCE_LABELS = {
    "modern_tcm": "现代中医",
    "teacher_qa": "老师问答",
    "classical_tcm": "古籍典籍",
    "public_medical": "医疗安全",
}

SOURCE_COLORS = {
    "modern_tcm": "#2f8f5b",
    "teacher_qa": "#b9873b",
    "classical_tcm": "#26706e",
    "public_medical": "#d06b42",
}

SOURCE_BG = {
    "modern_tcm": "#eaf7ef",
    "teacher_qa": "#fff5df",
    "classical_tcm": "#e8f5f3",
    "public_medical": "#fff0e9",
}


def source_label(source_type: str) -> str:
    """Return the display label for a source type."""

    return SOURCE_LABELS.get(str(source_type), str(source_type) or "未知")


def source_color(source_type: str) -> str:
    """Return the display color for a source type."""

    return SOURCE_COLORS.get(str(source_type), "#8b948d")


def source_bg(source_type: str) -> str:
    """Return the background color for a source type."""

    return SOURCE_BG.get(str(source_type), "#f1f3f1")


def source_badge(source_type: str) -> str:
    """Return an HTML badge for source type."""

    label = escape(source_label(source_type))
    color = source_color(source_type)
    bg = source_bg(source_type)
    return (
        f'<span class="source-badge" style="color:{color};'
        f'background:{bg};border-color:{color}26;">{label}</span>'
    )


def fmt_score(value: Any, digits: int = 4) -> str:
    """Format a score-like optional value."""

    if value is None:
        return "未召回"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "未知"


def safe_text(value: Any) -> str:
    """HTML-escape text for custom cards."""

    return escape(str(value or ""))


@st.cache_data(show_spinner=False)
def load_metadata(index_dir: str) -> list[dict[str, Any]]:
    """Load FAISS metadata for non-model dashboard pages."""

    metadata_path = Path(index_dir) / "metadata.json"
    if not metadata_path.exists():
        return []
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    return [item for item in payload if isinstance(item, dict)]


@st.cache_data(show_spinner=False)
def load_knowledge_stats(index_dir: str) -> dict[str, Any]:
    """Load corpus statistics for the dashboard."""

    metadata = load_metadata(index_dir)
    counts = Counter(str(item.get("source_type", "unknown")) for item in metadata)
    config_path = Path(index_dir) / "index_config.json"
    config: dict[str, Any] = {}
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
    return {
        "total_chunks": len(metadata),
        "source_counts": dict(counts),
        "config": config,
    }


def empty_state(title: str, description: str) -> None:
    """Render a standard empty state."""

    st.markdown(
        f"""
<div class="empty-state">
  <div class="empty-title">{safe_text(title)}</div>
  <div class="empty-desc">{safe_text(description)}</div>
</div>
        """,
        unsafe_allow_html=True,
    )

