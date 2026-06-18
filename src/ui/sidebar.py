"""Sidebar navigation and parameter controls."""

from __future__ import annotations

import streamlit as st

from src.config import DEFAULT_SETTINGS
from src.runtime import runtime_device_info


NAV_ITEMS = (
    ("qa", "🌿", "智能问答"),
    ("history", "🕘", "历史记录"),
    ("knowledge", "📚", "知识库"),
    ("stats", "📊", "数据统计"),
    ("settings", "⚙️", "系统设置"),
)

SEARCH_SCOPE_OPTIONS = ("全部", "老师问答数据", "古籍原文", "现代资料")
ANSWER_MODE_OPTIONS = ("LLM 综合回答", "baseline 文献句子回答", "抽取式阅读理解")


def _go_to(page: str) -> None:
    """Switch the active product page."""

    st.session_state.current_page = page


def render_sidebar() -> dict[str, object]:
    """Render the left navigation and return active query settings."""

    with st.sidebar:
        st.markdown(
            """
<div class="app-sidebar">
  <div class="sidebar-brand">
    <div class="sidebar-logo">医</div>
    <div>
      <div class="sidebar-title">中医文献问答</div>
      <div class="small-muted">RAG 阅读理解</div>
    </div>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )

        for page, icon, label in NAV_ITEMS:
            active = st.session_state.current_page == page
            st.button(
                f"{icon} {label}",
                key=f"nav_{page}",
                type="primary" if active else "secondary",
                use_container_width=True,
                on_click=_go_to,
                args=(page,),
            )

        with st.container(border=True):
            st.markdown(
                '<span class="param-card-marker"></span>'
                '<div class="param-title">问答参数</div>',
                unsafe_allow_html=True,
            )
            st.slider(
                "Top-k",
                min_value=1,
                max_value=20,
                key="top_k",
            )
            st.slider(
                "相似度阈值",
                min_value=-1.0,
                max_value=1.0,
                step=0.05,
                key="score_threshold",
            )
            st.selectbox(
                "检索范围",
                SEARCH_SCOPE_OPTIONS,
                key="search_scope",
                help="第一人称医疗咨询在“全部”范围下优先检索现代资料和老师数据。",
            )
            st.checkbox("启用 BGE reranker", key="use_reranker")
            st.radio(
                "回答模式",
                ANSWER_MODE_OPTIONS,
                key="answer_mode",
            )
            st.checkbox("默认展开完整原文", key="show_full_evidence")

        device_info = runtime_device_info(DEFAULT_SETTINGS.runtime_device)
        device_label = (
            f"GPU · {device_info['gpu_name']}"
            if device_info["device"] == "cuda"
            else "CPU"
        )
        llm_label = (
            f"已配置 · {DEFAULT_SETTINGS.llm_model_name}"
            if DEFAULT_SETTINGS.llm_api_key
            else "未配置"
        )
        reranker_label = "已启用" if st.session_state.use_reranker else "未启用"
        st.markdown(
            f"""
<div class="sidebar-status">
  <div class="status-row"><span>LLM API</span><b>{llm_label}</b></div>
  <div class="status-row"><span>Reranker</span><b>{reranker_label}</b></div>
  <div class="status-row"><span>设备</span><b>{device_label}</b></div>
</div>
<div class="footer-note">本系统仅用于中医文献学习与知识检索，不替代医生诊断和治疗。</div>
            """,
            unsafe_allow_html=True,
        )

    return {
        "top_k": st.session_state.top_k,
        "score_threshold": st.session_state.score_threshold,
        "search_scope": st.session_state.search_scope,
        "use_reranker": st.session_state.use_reranker,
        "answer_mode": st.session_state.answer_mode,
        "show_full_evidence": st.session_state.show_full_evidence,
    }
