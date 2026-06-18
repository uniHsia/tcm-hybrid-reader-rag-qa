"""Renderers for answers, evidence, and dashboard side panels."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

from src.app_presenter import evidence_display_items, structured_answer_sections
from src.config import DEFAULT_SETTINGS
from src.ui.components import (
    empty_state,
    fmt_score,
    safe_text,
    source_badge,
    source_bg,
    source_color,
    source_label,
)
from src.ui.state import add_favorite, add_feedback, request_reset_settings, toggle_evidence


SCOPE_SOURCE_TYPES = {
    "全部": ("modern_tcm", "teacher_qa", "public_medical", "classical_tcm"),
    "现代资料": ("modern_tcm", "public_medical"),
    "老师问答数据": ("teacher_qa",),
    "古籍原文": ("classical_tcm",),
}


def render_product_header() -> None:
    """Render top product identity without crowding the app body."""

    st.markdown(
        """
<div class="product-header">
  <div class="brand-wrap">
    <div class="brand-logo">医</div>
    <div>
      <div class="brand-title">中医文献智能问答系统</div>
      <div class="brand-subtitle">基于多源中医知识库的检索增强阅读理解系统</div>
    </div>
  </div>
  <div class="top-status">
    <span class="status-pill">生产环境</span>
    <span class="status-pill">多源知识库</span>
    <span class="status-pill">医疗安全模式</span>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_scope_chips(search_scope: str) -> None:
    """Render selected source types below the question box."""

    active_types = set(SCOPE_SOURCE_TYPES.get(search_scope, SCOPE_SOURCE_TYPES["全部"]))
    chips = []
    for source_type in ("modern_tcm", "teacher_qa", "public_medical", "classical_tcm"):
        active = " active" if source_type in active_types else ""
        chips.append(f'<span class="scope-chip{active}">{source_type}</span>')
    st.markdown(
        f'<div class="source-chip-row">{"".join(chips)}</div>',
        unsafe_allow_html=True,
    )


def render_reader_result(result: dict[str, Any]) -> None:
    """Render Reader extraction status without affecting the main RAG answer."""

    message = str(result.get("reader_message") or "").strip()
    if result.get("reader_used"):
        source_content = str(result.get("reader_source_content") or "")
        preview = source_content[:260] + ("..." if len(source_content) > 260 else "")
        status = str(result.get("reader_status") or "weak_candidate")
        question_type = str(result.get("reader_question_type") or "unknown")
        is_short = bool(result.get("reader_is_short_answer_question"))
        status_label = {
            "high_confidence": "高置信候选",
            "weak_candidate": "弱候选",
            "hidden_or_reference_only": "仅作参考",
        }.get(status, status)
        st.markdown(
            f"""
<div class="reader-card">
  <div class="reader-header">
    <span class="reader-status enabled">Reader {safe_text(status_label)}</span>
    <span>confidence：{float(result.get("reader_confidence", 0.0)):.4f}</span>
  </div>
  <div class="meta-line">
    <span>问题类型：{safe_text(question_type)}</span>
    <span>短答案抽取型：{'是' if is_short else '否'}</span>
  </div>
  <div class="answer-section-title">Reader 抽取答案</div>
  <div class="answer-text">{safe_text(result.get("reader_answer", ""))}</div>
  <div class="meta-line">
    <span>来源标题：{safe_text(result.get("reader_source_title", ""))}</span>
    <span>来源片段：{safe_text(result.get("reader_source_chunk_id", ""))}</span>
  </div>
  {f'<div class="safe-note">{safe_text(message)}</div>' if message else ''}
  <div class="reader-source">{safe_text(preview)}</div>
</div>
            """,
            unsafe_allow_html=True,
        )
    elif message:
        st.markdown(
            f"""
<div class="reader-card">
  <div class="reader-header">
    <span class="reader-status disabled">Reader 未启用</span>
  </div>
  <div class="answer-text">{safe_text(message)}</div>
  <div class="small-muted">未训练 Reader，可运行 <code>python train_reader.py</code> 生成模型。</div>
</div>
            """,
            unsafe_allow_html=True,
        )


def render_answer_card(result: dict[str, Any] | None) -> None:
    """Render the answer card with copy/favorite/feedback interactions."""

    with st.container(border=True):
        st.markdown('<span class="answer-card-marker"></span>', unsafe_allow_html=True)
        left, copy_col, fav_col, feedback_col = st.columns([1, 0.12, 0.10, 0.10])
        with left:
            st.markdown("### AI 综合回答")
        has_result = result is not None
        with copy_col:
            if st.button("复制答案", key="copy_answer", disabled=not has_result):
                st.session_state.answer_copy_visible = True
                st.toast("答案已准备复制")
        with fav_col:
            if st.button("收藏", key="favorite_answer", disabled=not has_result):
                added = add_favorite(st.session_state.question, result or {})
                st.toast("已收藏" if added else "该答案已在收藏中")
        with feedback_col:
            if st.button("反馈", key="show_feedback", disabled=not has_result):
                st.session_state.feedback_visible = not st.session_state.feedback_visible

        if not result:
            empty_state(
                "等待提问",
                "输入问题并点击“生成答案”，系统会检索文献、精排证据并生成可追溯回答。",
            )
            return

        structured = result.get("structured_answer") or {}
        for label, content in structured_answer_sections(
            structured, result.get("answer", "")
        ):
            st.markdown(
                f'<div class="answer-section-title">{safe_text(label)}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="answer-text">{safe_text(content)}</div>',
                unsafe_allow_html=True,
            )

        citations = structured.get("citations") or []
        if citations:
            pills = "".join(
                f'<span class="citation-pill">[{int(citation)}]</span>'
                for citation in citations
            )
            st.markdown(
                f'<div class="answer-section-title">引用编号</div>{pills}',
                unsafe_allow_html=True,
            )

        if result.get("safety_notice"):
            st.markdown(
                f'<div class="safe-note"><b>安全提醒：</b>{safe_text(result["safety_notice"])}</div>',
                unsafe_allow_html=True,
            )
        if result.get("fallback_reason"):
            st.warning(f"已自动降级为 baseline：{result['fallback_reason']}")
        if result.get("message"):
            st.info(result["message"])

        render_reader_result(result)

        st.markdown(
            f"""
<div class="meta-line">
  <span>请求回答模式：{safe_text(result.get("answer_mode_requested", "未知"))}</span>
  <span>实际回答模式：{safe_text(result.get("answer_mode_used", "未知"))}</span>
  <span>推理耗时：{float(result.get("latency", 0.0)):.4f} 秒</span>
</div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.answer_copy_visible:
            st.text_area(
                "答案复制区",
                value=str(result.get("answer", "")),
                height=150,
                key="copy_answer_text_area",
                disabled=True,
            )

        if st.session_state.feedback_visible:
            with st.form("feedback_form", clear_on_submit=True):
                rating = st.slider("评分", min_value=1, max_value=5, value=4, key="feedback_rating")
                feedback_type = st.selectbox(
                    "问题类型",
                    ("准确", "不准确", "引用不支持", "不安全", "其他"),
                    key="feedback_type",
                )
                feedback_content = st.text_area(
                    "文字反馈",
                    placeholder="请描述你的反馈，便于后续优化。",
                    key="feedback_content",
                )
                submitted = st.form_submit_button("提交反馈")
                if submitted:
                    add_feedback(
                        st.session_state.question,
                        result,
                        rating,
                        feedback_type,
                        feedback_content,
                    )
                    st.session_state.feedback_visible = False
                    st.success("感谢反馈")


def render_evidence_list(result: dict[str, Any] | None) -> None:
    """Render compact evidence cards with expandable full text."""

    evidence_items = evidence_display_items((result or {}).get("evidence", []))
    st.markdown(
        f"""
<div class="section-heading">
  <h3>证据与引用（共 {len(evidence_items)} 条）</h3>
  <span class="small-muted">按最终相关性排序</span>
</div>
        """,
        unsafe_allow_html=True,
    )
    if not evidence_items:
        empty_state("暂无证据", "生成答案后将展示检索命中的 Top-k 文献片段。")
        return

    for evidence in evidence_items:
        citation_id = int(evidence["citation_id"])
        chunk_id = str(evidence.get("chunk_id") or citation_id)
        expanded = bool(st.session_state.expanded_evidence.get(chunk_id, False))
        content = str(evidence.get("content") or "")
        show_full = expanded or st.session_state.show_full_evidence
        preview = content if show_full else content[:240] + ("..." if len(content) > 240 else "")
        with st.container():
            st.markdown(
                f"""
<div class="evidence-card">
  <div class="evidence-header">
    <div class="rank-box">{citation_id}</div>
    <div class="evidence-title">{safe_text(evidence.get("title") or "未命名文献")}</div>
    <div>{source_badge(str(evidence.get("source_type") or "未知"))}</div>
  </div>
  <div class="score-grid">
    <div class="score-box"><span>Rerank Score</span><b>{fmt_score(evidence.get("rerank_score"), 4)}</b></div>
    <div class="score-box"><span>Vector Score</span><b>{fmt_score(evidence.get("vector_score"), 4)}</b></div>
    <div class="score-box"><span>BM25 Score</span><b>{fmt_score(evidence.get("bm25_score"), 3)}</b></div>
  </div>
  <div class="evidence-content">{safe_text(preview)}</div>
  <div class="meta-line">
    <span>来源：{safe_text(evidence.get("source", "未知"))}</span>
    <span>片段编号：{safe_text(chunk_id)}</span>
  </div>
</div>
                """,
                unsafe_allow_html=True,
            )
            button_label = "收起原文" if expanded else "展开原文"
            if st.button(button_label, key=f"toggle_evidence_{chunk_id}"):
                toggle_evidence(chunk_id)
                st.rerun()


def render_source_distribution(stats: dict[str, Any]) -> None:
    """Render source distribution with horizontal bars."""

    counts = stats.get("source_counts", {})
    total = max(int(stats.get("total_chunks") or 0), 1)
    with st.container(border=True):
        st.markdown('<span class="right-panel-card-marker"></span>', unsafe_allow_html=True)
        st.markdown('<div class="right-title">来源分布</div>', unsafe_allow_html=True)
        for source_type in ("teacher_qa", "classical_tcm", "modern_tcm", "public_medical"):
            count = int(counts.get(source_type, 0))
            width = count / total * 100
            st.markdown(
                f"""
<div class="bar-label">
  <span>{source_badge(source_type)}</span>
  <span>{count}（{width:.1f}%）</span>
</div>
<div class="bar-track"><div class="bar-fill" style="width:{width:.2f}%;background:{source_color(source_type)};"></div></div>
                """,
                unsafe_allow_html=True,
            )


def render_retrieval_detail(result: dict[str, Any] | None, params: dict[str, Any]) -> None:
    """Render retrieval details."""

    hit_count = len((result or {}).get("evidence", [])) if result else 0
    latency = f"{float((result or {}).get('latency', 0.0)):.2f} s" if result else "-"
    with st.container(border=True):
        st.markdown('<span class="right-panel-card-marker"></span>', unsafe_allow_html=True)
        st.markdown('<div class="right-title">检索详情</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
<div class="info-row"><span>检索时间</span><span>{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</span></div>
<div class="info-row"><span>检索方式</span><span>语义 + BM25 + BGE 精排</span></div>
<div class="info-row"><span>命中总数</span><span>{hit_count}</span></div>
<div class="info-row"><span>Top-k</span><span>{int(params["top_k"])}</span></div>
<div class="info-row"><span>耗时</span><span>{latency}</span></div>
            """,
            unsafe_allow_html=True,
        )


def render_current_settings(params: dict[str, Any]) -> None:
    """Render current settings and reset action."""

    llm_state = (
        f"已配置 · {DEFAULT_SETTINGS.llm_model_name}"
        if DEFAULT_SETTINGS.llm_api_key
        else "未配置"
    )
    with st.container(border=True):
        st.markdown('<span class="right-panel-card-marker"></span>', unsafe_allow_html=True)
        title_col, reset_col = st.columns([1, 0.48])
        with title_col:
            st.markdown('<div class="right-title">当前设置</div>', unsafe_allow_html=True)
        with reset_col:
            if st.button("恢复默认设置", key="reset_settings", use_container_width=True):
                request_reset_settings()
        st.markdown(
            f"""
<div class="info-row"><span>知识库</span><span>本地中医核心库</span></div>
<div class="info-row"><span>检索范围</span><span>{safe_text(params["search_scope"])}</span></div>
<div class="info-row"><span>回答模式</span><span>{safe_text(params["answer_mode"])}</span></div>
<div class="info-row"><span>Reranker</span><span>{'已启用' if params["use_reranker"] else '未启用'}</span></div>
<div class="info-row"><span>LLM API</span><span>{safe_text(llm_state)}</span></div>
            """,
            unsafe_allow_html=True,
        )


def render_score_overview(result: dict[str, Any] | None) -> None:
    """Render Top-k score bars."""

    evidence_items = evidence_display_items((result or {}).get("evidence", []))
    with st.container(border=True):
        st.markdown('<span class="right-panel-card-marker"></span>', unsafe_allow_html=True)
        st.markdown('<div class="right-title">相关性分布</div>', unsafe_allow_html=True)
        if not evidence_items:
            st.caption("暂无检索分数。")
            return
        max_score = max(
            [float(item.get("rerank_score") or 0.0) for item in evidence_items] or [1.0]
        )
        max_score = max(max_score, 1e-6)
        for item in evidence_items[:5]:
            score = float(item.get("rerank_score") or 0.0)
            width = max(2.0, min(100.0, score / max_score * 100))
            st.markdown(
                f"""
<div class="bar-label">
  <span>[{int(item["citation_id"])}] {safe_text(source_label(str(item.get("source_type", ""))))}</span>
  <span>{score:.3f}</span>
</div>
<div class="bar-track"><div class="bar-fill" style="width:{width:.1f}%;"></div></div>
                """,
                unsafe_allow_html=True,
            )


def render_safety_tip() -> None:
    """Render safety disclaimer card."""

    with st.container(border=True):
        st.markdown('<span class="right-panel-card-marker"></span>', unsafe_allow_html=True)
        st.markdown('<div class="right-title">小贴士</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="safe-note">本系统仅用于中医文献学习与知识检索，不替代医生诊断和治疗。</div>',
            unsafe_allow_html=True,
        )
