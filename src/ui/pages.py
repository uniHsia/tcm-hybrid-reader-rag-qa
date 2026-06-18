"""Page renderers for the Streamlit product UI."""

from __future__ import annotations

from typing import Any, Callable

import streamlit as st

from src.config import DEFAULT_SETTINGS
from src.ui.components import (
    empty_state,
    load_metadata,
    safe_text,
    source_badge,
    source_label,
)
from src.ui.renderers import (
    render_answer_card,
    render_current_settings,
    render_evidence_list,
    render_product_header,
    render_retrieval_detail,
    render_safety_tip,
    render_scope_chips,
    render_score_overview,
    render_source_distribution,
)
from src.ui.state import add_history_item


SCOPE_MAP = {
    "全部": "all",
    "老师问答数据": "teacher",
    "古籍原文": "classical",
    "现代资料": "modern",
}

ANSWER_MODE_MAP = {
    "LLM 综合回答": "api",
    "baseline 文献句子回答": "baseline",
    "抽取式阅读理解": "baseline",
}


def render_qa_page(
    load_pipeline: Callable[[], Any], stats: dict[str, Any], params: dict[str, Any]
) -> None:
    """Render the main QA page."""

    render_product_header()
    main_col, right_col = st.columns([0.78, 0.22], gap="large")

    with main_col:
        with st.container(border=True):
            st.markdown('<div class="query-panel">', unsafe_allow_html=True)
            st.text_area(
                "问题输入",
                key="question",
                height=96,
                placeholder="请输入问题，例如：四君子汤主要治疗什么证候？",
                label_visibility="collapsed",
            )
            action_cols = st.columns([0.78, 0.22])
            with action_cols[0]:
                render_scope_chips(str(params["search_scope"]))
            with action_cols[1]:
                generate = st.button(
                    "生成答案",
                    type="primary",
                    key="generate_answer",
                    use_container_width=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        if generate:
            question = str(st.session_state.question).strip()
            if not question:
                st.warning("请输入问题后再生成答案。")
            else:
                mode = "reader" if params["answer_mode"] == "抽取式阅读理解" else "rag"
                with st.status("正在检索文献", expanded=True) as status:
                    status.update(label="正在检索文献")
                    status.write("正在执行 FAISS 语义检索与 BM25 关键词召回...")
                    status.update(label="正在进行 reranker 精排")
                    status.write("正在合并候选片段并使用 BGE reranker 重新排序...")
                    status.update(label="正在调用 LLM 生成答案")
                    try:
                        result = load_pipeline().answer(
                            question,
                            mode,
                            int(params["top_k"]),
                            float(params["score_threshold"]),
                            search_scope=SCOPE_MAP[str(params["search_scope"])],
                            use_reranker=bool(params["use_reranker"]),
                            answer_mode=ANSWER_MODE_MAP[str(params["answer_mode"])],
                        )
                    except Exception as exc:
                        status.update(label="生成失败", state="error")
                        st.error(f"系统启动失败：{exc}")
                    else:
                        st.session_state.last_result = result
                        st.session_state.answer_copy_visible = False
                        st.session_state.feedback_visible = False
                        add_history_item(question, result)
                        status.update(label="答案生成完成", state="complete")

        render_answer_card(st.session_state.last_result)
        render_evidence_list(st.session_state.last_result)

    with right_col:
        render_source_distribution(stats)
        render_retrieval_detail(st.session_state.last_result, params)
        render_current_settings(params)
        render_score_overview(st.session_state.last_result)
        render_safety_tip()


def render_history_page() -> None:
    """Render session history page."""

    render_product_header()
    st.markdown("### 历史记录")
    history = list(st.session_state.get("history", []))
    if not history:
        empty_state("暂无历史记录", "每次生成答案后，问题、答案、耗时和模式都会保存在当前会话中。")
        return

    clear_col, count_col = st.columns([0.22, 0.78])
    with clear_col:
        if st.button("清空历史", key="clear_history", use_container_width=True):
            st.session_state.history = []
            st.toast("历史记录已清空")
            st.rerun()
    with count_col:
        st.caption(f"当前会话共 {len(history)} 条历史记录")

    for index, item in enumerate(history):
        with st.container(border=True):
            st.markdown(f"**{safe_text(item.get('question', ''))}**")
            st.caption(
                f"{item.get('timestamp', '')} · {item.get('mode', '')} · "
                f"{float(item.get('latency', 0.0)):.4f} 秒"
            )
            st.write(str(item.get("answer", ""))[:260] + ("..." if len(str(item.get("answer", ""))) > 260 else ""))
            if st.button("回填并查看", key=f"restore_history_{index}"):
                st.session_state.question = str(item.get("question", ""))
                st.session_state.last_result = item.get("result")
                st.session_state.nav_sync_target = "qa"
                st.toast("已回填历史问题")
                st.rerun()


def render_knowledge_page(stats: dict[str, Any]) -> None:
    """Render knowledge-base overview."""

    render_product_header()
    metadata = load_metadata(str(DEFAULT_SETTINGS.index_dir))
    st.markdown("### 知识库")

    metric_cols = st.columns(4)
    counts = stats.get("source_counts", {})
    for column, source_type in zip(
        metric_cols, ("teacher_qa", "classical_tcm", "modern_tcm", "public_medical")
    ):
        column.metric(source_label(source_type), int(counts.get(source_type, 0)))

    source_filter = st.selectbox(
        "source_type 过滤",
        ("全部", "teacher_qa", "classical_tcm", "modern_tcm", "public_medical"),
        key="knowledge_source_filter",
    )
    filtered = [
        item
        for item in metadata
        if source_filter == "全部" or str(item.get("source_type")) == source_filter
    ]
    st.caption(f"当前筛选结果：{len(filtered)} 条 chunk")

    rows = []
    for item in filtered[-50:]:
        content = str(item.get("content", ""))
        rows.append(
            {
                "source_type": item.get("source_type", ""),
                "title": item.get("title", ""),
                "chunk_id": item.get("chunk_id", ""),
                "source": item.get("source", ""),
                "content_preview": content[:120] + ("..." if len(content) > 120 else ""),
            }
        )
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        empty_state("没有匹配的知识片段", "请调整 source_type 过滤条件。")


def render_stats_page(stats: dict[str, Any]) -> None:
    """Render session and knowledge-base statistics."""

    render_product_header()
    st.markdown("### 数据统计")
    history = list(st.session_state.get("history", []))
    latencies = [float(item.get("latency", 0.0)) for item in history]
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    metric_cols = st.columns(4)
    metric_cols[0].metric("知识库总 chunk 数", int(stats.get("total_chunks", 0)))
    metric_cols[1].metric("当前会话问题数", len(history))
    metric_cols[2].metric("平均耗时", f"{avg_latency:.2f} 秒" if history else "-")
    metric_cols[3].metric("收藏数量", len(st.session_state.get("favorites", [])))

    left, right = st.columns([0.55, 0.45], gap="large")
    with left:
        render_source_distribution(stats)
    with right:
        render_score_overview(st.session_state.get("last_result"))

    if not history:
        empty_state("暂无会话统计", "生成答案后将展示最近问题、耗时和回答模式。")
    else:
        rows = [
            {
                "timestamp": item.get("timestamp", ""),
                "question": item.get("question", ""),
                "mode": item.get("mode", ""),
                "latency": item.get("latency", 0.0),
            }
            for item in history[:20]
        ]
        st.dataframe(rows, use_container_width=True, hide_index=True)


def render_settings_page(params: dict[str, Any]) -> None:
    """Render read-only settings and session counts."""

    render_product_header()
    st.markdown("### 系统设置")
    left, right = st.columns([0.6, 0.4], gap="large")

    llm_configured = bool(DEFAULT_SETTINGS.llm_api_key)
    with left:
        with st.container(border=True):
            st.markdown("**当前配置**")
            st.markdown(
                f"""
<div class="info-row"><span>LLM API</span><span>{'已配置' if llm_configured else '未配置'}</span></div>
<div class="info-row"><span>LLM_MODEL_NAME</span><span>{safe_text(DEFAULT_SETTINGS.llm_model_name)}</span></div>
<div class="info-row"><span>RERANKER_MODEL_NAME</span><span>{safe_text(DEFAULT_SETTINGS.reranker_model)}</span></div>
<div class="info-row"><span>默认 Top-k</span><span>{DEFAULT_SETTINGS.top_k}</span></div>
<div class="info-row"><span>默认阈值</span><span>{DEFAULT_SETTINGS.score_threshold:.2f}</span></div>
                """,
                unsafe_allow_html=True,
            )
        with st.container(border=True):
            st.markdown("**配置说明**")
            st.code(
                "set LLM_API_KEY=你的 DeepSeek API Key\n"
                "set LLM_MODE=api\n"
                "streamlit run app.py",
                language="cmd",
            )
            st.caption("页面仅展示当前环境配置，不会直接修改 .env 或系统环境变量。")

    with right:
        with st.container(border=True):
            st.markdown("**会话状态**")
            st.metric("历史记录", len(st.session_state.get("history", [])))
            st.metric("收藏", len(st.session_state.get("favorites", [])))
            st.metric("反馈", len(st.session_state.get("feedbacks", [])))
        render_current_settings(params)


def render_page(
    load_pipeline: Callable[[], Any],
    stats: dict[str, Any],
    params: dict[str, Any],
) -> None:
    """Route to the active page."""

    page = st.session_state.get("current_page", "qa")
    if page == "history":
        render_history_page()
    elif page == "knowledge":
        render_knowledge_page(stats)
    elif page == "stats":
        render_stats_page(stats)
    elif page == "settings":
        render_settings_page(params)
    else:
        render_qa_page(load_pipeline, stats, params)
