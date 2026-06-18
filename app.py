"""Product-style Streamlit frontend for the TCM literature QA system."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import DEFAULT_SETTINGS
from src.pipeline import TCMQAPipeline
from src.ui.components import load_knowledge_stats
from src.ui.pages import render_page
from src.ui.sidebar import render_sidebar
from src.ui.state import (
    apply_pending_reset,
    init_session_state,
    sync_navigation_state,
)
from src.ui.theme import inject_theme


st.set_page_config(
    page_title="中医文献智能问答系统",
    page_icon="医",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="正在加载向量索引和模型...")
def load_pipeline() -> TCMQAPipeline:
    """Cache the retrieval and QA pipeline across reruns."""

    return TCMQAPipeline()


def main() -> None:
    """Run the Streamlit app."""

    init_session_state()
    apply_pending_reset()
    sync_navigation_state()
    inject_theme()

    index_path = Path(DEFAULT_SETTINGS.index_dir) / "index.faiss"
    if not index_path.exists():
        st.warning("尚未构建向量索引。请先运行 `python run_build_index.py`。")
        return

    params = render_sidebar()
    stats = load_knowledge_stats(str(DEFAULT_SETTINGS.index_dir))
    render_page(load_pipeline, stats, params)


if __name__ == "__main__":
    main()
