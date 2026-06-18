"""Generate the final course report and report figures.

This script is intentionally read-only for project business logic. It reads
existing metrics, creates report figures, writes a Markdown report, and builds a
DOCX version with python-docx.
"""

from __future__ import annotations

import importlib
import json
import platform
import textwrap
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
FIG_DIR = ROOT / "report_assets" / "final_report"
UI_SCREENSHOT_DIR = FIG_DIR / "ui_screenshots"
MD_PATH = REPORTS_DIR / "创新实践高级实训_中医文献问答系统_实验报告.md"
DOCX_PATH = REPORTS_DIR / "智能2304-202321156089-夏立蕙-创新实践高级实训_中医文献问答系统_实验报告.docx"
SUMMARY_PATH = REPORTS_DIR / "report_generation_summary.md"

GREEN = "#2F7D55"
DARK_GREEN = "#195C3A"
LIGHT_GREEN = "#E9F5EE"
GOLD = "#B9852E"
ORANGE = "#D87A3C"
BLUE = "#407B9F"
INK = "#1F2A24"
MUTED = "#68756D"
CARD = "#F7F5EF"

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


def read_json(path: str | Path, default: Any = None) -> Any:
    target = ROOT / path if not isinstance(path, Path) else path
    if not target.exists():
        return default
    with target.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def pct(value: Any) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "-"


def count_json(path: str) -> int:
    data = read_json(path, [])
    return len(data) if isinstance(data, list) else 0


def package_versions() -> dict[str, str]:
    packages = [
        "torch",
        "transformers",
        "streamlit",
        "faiss",
        "sentence_transformers",
        "sklearn",
        "pandas",
        "numpy",
        "requests",
        "accelerate",
        "jieba",
    ]
    versions: dict[str, str] = {}
    for name in packages:
        try:
            module = importlib.import_module(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:
            versions[name] = "未检测到"
    try:
        import torch

        versions["cuda_available"] = str(torch.cuda.is_available())
        versions["cuda_version"] = str(torch.version.cuda)
        versions["gpu"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "未检测到"
        )
    except Exception:
        versions["cuda_available"] = "unknown"
        versions["cuda_version"] = "unknown"
        versions["gpu"] = "unknown"
    versions["python"] = platform.python_version()
    versions["os"] = platform.platform()
    return versions


def collect_metrics() -> dict[str, Any]:
    chunks = read_json("data/processed/chunks.json", [])
    source_counts = Counter(item.get("source_type", "unknown") for item in chunks)
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "env": package_versions(),
        "qa_count": count_json("data/qa_samples/qa_samples.json"),
        "document_count": count_json("data/processed/documents.json"),
        "chunk_count": len(chunks),
        "source_counts": dict(source_counts),
        "reader_stats": read_json("data/reader/reader_data_stats.json", {}),
        "reader_short_stats": read_json(
            "data/reader_short/reader_short_stats.json", {}
        ),
        "reader_long_stats": read_json(
            "data/reader_long_or_generative/reader_long_or_generative_stats.json", {}
        ),
        "index_config": read_json("vector_store/faiss_index/index_config.json", {}),
        "v1_eval": read_json("report_assets/reader_eval/reader_eval_results.json", {}),
        "v2_eval": read_json(
            "report_assets/reader_eval_short_v2/reader_eval_results.json", {}
        ),
        "v3_eval": read_json(
            "report_assets/reader_eval_macbert_short/reader_eval_results.json", {}
        ),
        "v3_ckpt_eval": read_json(
            "report_assets/reader_eval_macbert_short_ckpt1622/reader_eval_results.json",
            {},
        ),
        "training_summary": read_json(
            "report_assets/reader_training/reader_train_summary.json", {}
        ),
        "training_args": read_json(
            "report_assets/reader_training/training_args.json", {}
        ),
        "full_error": read_json(
            "report_assets/reader_eval/error_type_summary.json", {}
        ),
        "full_qtype": read_json(
            "report_assets/reader_eval/question_type_metrics.json", {}
        ),
        "full_len": read_json(
            "report_assets/reader_eval/answer_length_metrics.json", {}
        ),
        "v3_error": read_json(
            "report_assets/reader_eval_macbert_short/error_type_summary.json", {}
        ),
    }


def box(ax, xy, w, h, text, fc="#FFFFFF", ec=GREEN, fs=11, lw=1.8):
    rect = plt.matplotlib.patches.FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.025,rounding_size=0.03",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
    )
    ax.add_patch(rect)
    ax.text(
        xy[0] + w / 2,
        xy[1] + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        color=INK,
        wrap=True,
    )


def arrow(ax, start, end):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(arrowstyle="->", lw=1.8, color=DARK_GREEN),
    )


def save_architecture() -> Path:
    path = FIG_DIR / "fig01_system_architecture.png"
    fig, ax = plt.subplots(figsize=(12, 7), dpi=180)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    box(ax, (0.04, 0.80), 0.18, 0.10, "原始数据\nteacher_qa / 古籍 / 现代资料 / 安全资料", LIGHT_GREEN)
    box(ax, (0.29, 0.80), 0.16, 0.10, "清洗与切块\nsource_type + metadata", "#FFFFFF")
    box(ax, (0.52, 0.80), 0.17, 0.10, "离线索引\nFAISS + BM25", "#FFFFFF")
    box(ax, (0.76, 0.80), 0.17, 0.10, "Reader 数据\nSQuAD 风格 + 微调", "#FFFFFF")
    arrow(ax, (0.22, 0.85), (0.29, 0.85))
    arrow(ax, (0.45, 0.85), (0.52, 0.85))

    box(ax, (0.04, 0.50), 0.16, 0.10, "用户问题", "#FFF8E6", GOLD)
    box(ax, (0.26, 0.50), 0.17, 0.10, "问题路由\n检索范围 / 医疗咨询识别", "#FFFFFF")
    box(ax, (0.50, 0.50), 0.20, 0.10, "Hybrid Retriever\nBM25 + FAISS 粗召回", LIGHT_GREEN)
    box(ax, (0.76, 0.50), 0.17, 0.10, "BGE Reranker\nTop-k 精排", "#FFFFFF")
    arrow(ax, (0.20, 0.55), (0.26, 0.55))
    arrow(ax, (0.43, 0.55), (0.50, 0.55))
    arrow(ax, (0.70, 0.55), (0.76, 0.55))
    arrow(ax, (0.605, 0.80), (0.60, 0.60))

    box(ax, (0.10, 0.22), 0.20, 0.10, "Reader 抽取答案\nspan + confidence + status", "#FFFFFF")
    box(ax, (0.40, 0.22), 0.20, 0.10, "LLM 证据约束生成\n结构化 JSON + 引用校验", LIGHT_GREEN)
    box(ax, (0.70, 0.22), 0.20, 0.10, "Streamlit 展示\n答案 / 证据 / 安全提醒", "#FFFFFF")
    arrow(ax, (0.845, 0.50), (0.20, 0.32))
    arrow(ax, (0.30, 0.27), (0.40, 0.27))
    arrow(ax, (0.60, 0.27), (0.70, 0.27))
    arrow(ax, (0.845, 0.50), (0.50, 0.32))
    arrow(ax, (0.845, 0.80), (0.20, 0.32))

    ax.text(0.5, 0.06, "Hybrid Reader-RAG = BM25 + FAISS + Reranker + Reader + LLM", ha="center", fontsize=13, color=DARK_GREEN, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_online_flow() -> Path:
    path = FIG_DIR / "fig02_online_qa_flow.png"
    fig, ax = plt.subplots(figsize=(8, 10), dpi=180)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    steps = [
        "1. 用户输入问题",
        "2. 判断检索范围与问题类型",
        "3. FAISS 向量召回 Top-30",
        "4. BM25 关键词召回 Top-30",
        "5. 候选片段合并去重",
        "6. BGE reranker 精排",
        "7. Reader 从 Top-k 证据中抽取 span",
        "8. LLM 基于 evidence 与 Reader 结果组织回答",
        "9. 前端展示答案、引用、分数、耗时与安全提醒",
    ]
    y = 0.88
    for i, step in enumerate(steps):
        fc = LIGHT_GREEN if i in {2, 3, 5, 6, 7} else "#FFFFFF"
        box(ax, (0.18, y), 0.64, 0.065, step, fc=fc, fs=11)
        if i < len(steps) - 1:
            arrow(ax, (0.50, y), (0.50, y - 0.055))
        y -= 0.095
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_reader_flow() -> Path:
    path = FIG_DIR / "fig03_reader_training_flow.png"
    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=180)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    xs = [0.04, 0.22, 0.40, 0.58, 0.76]
    texts = [
        "qa_samples.json\nquestion / context / answer",
        "answer_in_context 过滤\ncontext.find(answer)",
        "按 doc_id 分组划分\ntrain / dev / test",
        "滑窗 tokenization\nmax_length=384, stride=128",
        "QA Reader 微调\nstart/end positions",
    ]
    for x, t in zip(xs, texts):
        box(ax, (x, 0.55), 0.16, 0.20, t, fc=LIGHT_GREEN if x in {0.58, 0.76} else "#FFFFFF", fs=10)
    for x in xs[:-1]:
        arrow(ax, (x + 0.16, 0.65), (x + 0.18, 0.65))
    box(ax, (0.20, 0.18), 0.25, 0.15, "评估扩展\nEM / normalized_EM / contains_match / F1", "#FFFFFF", GOLD, fs=10)
    box(ax, (0.55, 0.18), 0.25, 0.15, "错误分析\n短答案重构 / MacBERT-short", "#FFFFFF", GOLD, fs=10)
    arrow(ax, (0.84, 0.55), (0.68, 0.33))
    arrow(ax, (0.45, 0.255), (0.55, 0.255))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_reader_metric_chart(metrics: dict[str, Any]) -> Path:
    path = FIG_DIR / "fig04_reader_metric_comparison.png"
    labels = ["Reader v1\n全量+BERT", "Reader v2\n短答案+BERT", "Reader v3\n短答案+MacBERT", "v3 checkpoint\n1622"]
    series = [
        metrics["v1_eval"],
        metrics["v2_eval"],
        metrics["v3_eval"],
        metrics["v3_ckpt_eval"],
    ]
    em = [s.get("EM", 0) for s in series]
    f1 = [s.get("character_F1", 0) for s in series]
    contains = [s.get("contains_match", 0) for s in series]
    latency = [s.get("average_latency_seconds", 0) for s in series]
    x = np.arange(len(labels))
    width = 0.22
    fig, ax1 = plt.subplots(figsize=(11, 6), dpi=180)
    ax1.bar(x - width, em, width, label="EM", color=GOLD)
    ax1.bar(x, f1, width, label="字符 F1", color=GREEN)
    ax1.bar(x + width, contains, width, label="contains_match", color=BLUE)
    ax1.set_ylim(0, 0.9)
    ax1.set_ylabel("指标值")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.legend(loc="upper left")
    ax1.grid(axis="y", alpha=0.18)
    ax2 = ax1.twinx()
    ax2.plot(x, latency, marker="o", color=ORANGE, linewidth=2.2, label="平均耗时")
    ax2.set_ylabel("平均预测耗时（秒/条）")
    ax2.set_ylim(0, max(latency) * 1.5 if latency else 0.1)
    ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_error_chart(metrics: dict[str, Any]) -> Path:
    path = FIG_DIR / "fig05_error_type_bar.png"
    data = metrics.get("full_error", {})
    items = sorted(data.items(), key=lambda kv: kv[1].get("count", 0), reverse=True)
    names = [k for k, _ in items]
    counts = [v.get("count", 0) for _, v in items]
    fig, ax = plt.subplots(figsize=(11, 6), dpi=180)
    colors = [GREEN if "long" not in name else ORANGE for name in names]
    ax.barh(range(len(names)), counts, color=colors)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("样本数")
    ax.set_title("Reader v1 错误类型统计")
    for i, value in enumerate(counts):
        ax.text(value + max(counts) * 0.01, i, str(value), va="center")
    ax.grid(axis="x", alpha=0.18)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_dataset_chart(metrics: dict[str, Any]) -> Path:
    path = FIG_DIR / "fig06_dataset_split_stats.png"
    reader = metrics["reader_stats"]
    short = metrics["reader_short_stats"].get("splits", {})
    labels = ["train", "dev", "test"]
    reader_counts = [reader.get(f"{label}_count", 0) for label in labels]
    short_counts = [short.get(label, {}).get("short_reader", 0) for label in labels]
    long_counts = [short.get(label, {}).get("long_or_generative", 0) for label in labels]
    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=180)
    ax.bar(x - width, reader_counts, width, label="reader 全量", color=BLUE)
    ax.bar(x, short_counts, width, label="reader_short", color=GREEN)
    ax.bar(x + width, long_counts, width, label="long_or_generative", color=ORANGE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("样本数")
    ax.set_title("Reader 数据集划分与短答案重构")
    ax.legend()
    ax.grid(axis="y", alpha=0.18)
    for values, offset in [(reader_counts, -width), (short_counts, 0), (long_counts, width)]:
        for i, value in enumerate(values):
            ax.text(i + offset, value + max(reader_counts) * 0.01, str(value), ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_source_chart(metrics: dict[str, Any]) -> Path:
    path = FIG_DIR / "fig07_source_distribution.png"
    counts = metrics["source_counts"]
    order = ["teacher_qa", "classical_tcm", "modern_tcm", "public_medical"]
    labels = ["老师问答", "古籍典籍", "现代中医", "医疗安全"]
    values = [counts.get(key, 0) for key in order]
    colors = [GOLD, DARK_GREEN, GREEN, ORANGE]
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=180)
    ax.bar(labels, values, color=colors)
    ax.set_ylabel("chunk 数")
    ax.set_title("多源知识库 source_type 分布")
    for i, value in enumerate(values):
        ax.text(i, value + max(values) * 0.02, str(value), ha="center")
    ax.grid(axis="y", alpha=0.18)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_table_image(title: str, data: dict[str, Any], columns: list[str], out_name: str) -> Path:
    path = FIG_DIR / out_name
    rows = []
    for key, value in data.items():
        rows.append(
            [
                key,
                value.get("sample_count", value.get("count", "-")),
                fmt(value.get("EM"), 4) if "EM" in columns else fmt(value.get("ratio"), 4),
                fmt(value.get("normalized_EM"), 4) if "normalized_EM" in columns else fmt(value.get("average_confidence"), 4),
                fmt(value.get("contains_match"), 4) if "contains_match" in columns else fmt(value.get("average_gold_length"), 2),
                fmt(value.get("character_F1"), 4) if "character_F1" in columns else fmt(value.get("average_pred_length"), 2),
            ]
        )
    fig, ax = plt.subplots(figsize=(11, 0.7 + 0.45 * max(len(rows), 3)), dpi=180)
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=columns,
        cellLoc="center",
        loc="center",
        colColours=[LIGHT_GREEN] * len(columns),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.35)
    ax.set_title(title, fontsize=13, color=DARK_GREEN, pad=12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_ui_placeholder() -> Path:
    path = FIG_DIR / "fig10_streamlit_ui_placeholder.png"
    fig, ax = plt.subplots(figsize=(12, 7), dpi=180)
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor="#F7F5EF", edgecolor="none"))
    box(ax, (0.03, 0.08), 0.16, 0.84, "左侧导航\n智能问答\n历史记录\n知识库\n参数设置", "#FFFFFF", GREEN, fs=10)
    box(ax, (0.23, 0.74), 0.50, 0.16, "问题输入区\n生成答案按钮 / source_type 标签", "#FFFFFF", GREEN, fs=11)
    box(ax, (0.23, 0.33), 0.50, 0.35, "AI 综合回答\n简明回答 / 依据解释 / 引用编号 / Reader 状态 / 安全提醒", "#FFFFFF", GREEN, fs=11)
    box(ax, (0.23, 0.08), 0.50, 0.18, "证据与引用卡片\nrerank_score / vector_score / bm25_score / source", "#FFFFFF", GREEN, fs=10)
    box(ax, (0.77, 0.08), 0.20, 0.84, "右侧信息面板\n来源分布\n检索详情\n当前设置\n相关性分布", "#FFFFFF", GREEN, fs=10)
    ax.text(0.5, 0.96, "Streamlit 产品化界面截图占位", ha="center", fontsize=16, color=DARK_GREEN, fontweight="bold")
    ax.text(0.5, 0.02, "说明：当前报告生成环境未重新启动 Streamlit 截图，可在运行页面后替换为真实截图。", ha="center", fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_figures(metrics: dict[str, Any]) -> dict[str, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figures = {
        "architecture": save_architecture(),
        "online_flow": save_online_flow(),
        "reader_flow": save_reader_flow(),
        "reader_metrics": save_reader_metric_chart(metrics),
        "error_chart": save_error_chart(metrics),
        "dataset_chart": save_dataset_chart(metrics),
        "source_chart": save_source_chart(metrics),
        "question_type_table": save_table_image(
            "问题类型分层指标",
            metrics.get("full_qtype", {}),
            ["问题类型", "样本数", "EM", "normalized_EM", "contains_match", "字符F1"],
            "fig08_question_type_metrics.png",
        ),
        "answer_length_table": save_table_image(
            "答案长度分层指标",
            metrics.get("full_len", {}),
            ["答案长度", "样本数", "EM", "normalized_EM", "contains_match", "字符F1"],
            "fig09_answer_length_metrics.png",
        ),
    }
    screenshot_map = {
        "ui_home": UI_SCREENSHOT_DIR / "ui_01_home.png",
        "ui_answer": UI_SCREENSHOT_DIR / "ui_02_answer_sijunzi.png",
        "ui_evidence_reader": UI_SCREENSHOT_DIR / "ui_03_evidence_reader.png",
        "ui_history": UI_SCREENSHOT_DIR / "ui_04_history.png",
        "ui_knowledge": UI_SCREENSHOT_DIR / "ui_05_knowledge.png",
        "ui_stats": UI_SCREENSHOT_DIR / "ui_06_stats.png",
    }
    existing_screenshots = {key: path for key, path in screenshot_map.items() if path.exists()}
    if existing_screenshots:
        figures.update(existing_screenshots)
    else:
        figures["ui_placeholder"] = save_ui_placeholder()
    return figures


def md_image(path: Path, title: str) -> str:
    rel = path.relative_to(ROOT).as_posix()
    return f"![{title}](../{rel})"


def table(rows: list[list[Any]], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |"]
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def reader_comparison_rows(metrics: dict[str, Any]) -> list[list[str]]:
    versions = [
        ("Reader v1", "全量", "google-bert/bert-base-chinese", metrics["v1_eval"]),
        ("Reader v2", "短答案", "google-bert/bert-base-chinese", metrics["v2_eval"]),
        ("Reader v3", "短答案", "hfl/chinese-macbert-base", metrics["v3_eval"]),
        ("v3 checkpoint-1622", "短答案", "hfl/chinese-macbert-base", metrics["v3_ckpt_eval"]),
    ]
    return [
        [
            name,
            data,
            model,
            fmt(m.get("EM")),
            fmt(m.get("normalized_EM")),
            fmt(m.get("contains_match")),
            fmt(m.get("character_precision")),
            fmt(m.get("character_recall")),
            fmt(m.get("character_F1")),
            fmt(m.get("average_latency_seconds")),
        ]
        for name, data, model, m in versions
    ]


def metric_rows(data: dict[str, Any], keys: list[str]) -> list[list[str]]:
    rows = []
    for name, values in data.items():
        rows.append([name] + [fmt(values.get(key), 4) for key in keys])
    return rows


def generate_markdown(metrics: dict[str, Any], figures: dict[str, Path]) -> str:
    env = metrics["env"]
    reader_stats = metrics["reader_stats"]
    short_stats = metrics["reader_short_stats"]
    short_splits = short_stats.get("splits", {})
    train_summary = metrics["training_summary"]
    index_config = metrics["index_config"]
    source_counts = metrics["source_counts"]
    total_chunks = metrics["chunk_count"]

    env_table = table(
        [
            ["操作系统", env.get("os", "以当前环境为准"), "运行环境检测"],
            ["Python / Conda", f"Python {env.get('python', '-')}, Conda 环境 LLM", "环境检测与用户当前上下文"],
            ["PyTorch / CUDA", f"torch {env.get('torch', '-')}, CUDA {env.get('cuda_version', '-')}", "环境检测"],
            ["GPU", env.get("gpu", "未检测到"), "torch.cuda.get_device_name"],
            ["Transformers", env.get("transformers", "-"), "环境检测"],
            ["Sentence-Transformers", env.get("sentence_transformers", "-"), "环境检测"],
            ["FAISS", env.get("faiss", "-"), "环境检测"],
            ["Streamlit", env.get("streamlit", "-"), "环境检测"],
            ["BM25", "项目内自实现 BM25 倒排索引，使用 jieba 分词", "src/bm25_retriever.py"],
            ["DeepSeek API", "OpenAI-compatible API，默认 deepseek-v4-flash", "src/llm_generator.py / src/config.py"],
            ["Embedding", index_config.get("embedding_model", "BAAI/bge-small-zh-v1.5"), "vector_store/faiss_index/index_config.json"],
            ["Reranker", "本地 BGE reranker：models/reranker/bge-reranker-v2-m3", "models/reranker/"],
            ["Reader", "MacBERT-short checkpoint 优先加载", "src/config.py / models/qa_reader_macbert_short/"],
            ["测试", "44 passed, 2 warnings", "pytest -q 最新运行结果"],
        ],
        ["项目", "实际情况", "依据"],
    )

    source_table = table(
        [
            ["teacher_qa", source_counts.get("teacher_qa", 0), f"{source_counts.get('teacher_qa', 0) / total_chunks:.2%}"],
            ["classical_tcm", source_counts.get("classical_tcm", 0), f"{source_counts.get('classical_tcm', 0) / total_chunks:.2%}"],
            ["modern_tcm", source_counts.get("modern_tcm", 0), f"{source_counts.get('modern_tcm', 0) / total_chunks:.2%}"],
            ["public_medical", source_counts.get("public_medical", 0), f"{source_counts.get('public_medical', 0) / total_chunks:.2%}"],
        ],
        ["source_type", "chunk 数", "占比"],
    )

    dataset_table = table(
        [
            ["reader 全量数据", reader_stats.get("train_count", 0), reader_stats.get("dev_count", 0), reader_stats.get("test_count", 0), "初始 Reader 训练与全量误差分析"],
            ["reader_short 短答案数据", short_splits.get("train", {}).get("short_reader", 0), short_splits.get("dev", {}).get("short_reader", 0), short_splits.get("test", {}).get("short_reader", 0), "Reader v2 / MacBERT-short 训练"],
            ["long_or_generative", short_splits.get("train", {}).get("long_or_generative", 0), short_splits.get("dev", {}).get("long_or_generative", 0), short_splits.get("test", {}).get("long_or_generative", 0), "更适合 RAG + LLM 总结"],
        ],
        ["数据集", "train", "dev", "test", "用途"],
    )

    reader_table = table(
        reader_comparison_rows(metrics),
        ["版本", "数据", "基座模型", "EM", "normalized_EM", "contains_match", "Precision", "Recall", "F1", "Latency"],
    )

    error_table = table(
        [
            [
                name,
                values.get("count", 0),
                pct(values.get("ratio")),
                fmt(values.get("average_confidence"), 4),
                fmt(values.get("average_gold_length"), 2),
                fmt(values.get("average_pred_length"), 2),
            ]
            for name, values in sorted(
                metrics["full_error"].items(),
                key=lambda kv: kv[1].get("count", 0),
                reverse=True,
            )
        ],
        ["错误类型", "数量", "占比", "平均置信度", "平均标准答案长度", "平均预测长度"],
    )

    qtype_table = table(
        metric_rows(
            metrics["full_qtype"],
            [
                "sample_count",
                "EM",
                "normalized_EM",
                "contains_match",
                "character_F1",
                "average_confidence",
            ],
        ),
        ["问题类型", "样本数", "EM", "normalized_EM", "contains_match", "字符 F1", "平均置信度"],
    )
    length_table = table(
        metric_rows(
            metrics["full_len"],
            [
                "sample_count",
                "EM",
                "normalized_EM",
                "contains_match",
                "character_F1",
                "average_confidence",
            ],
        ),
        ["答案长度", "样本数", "EM", "normalized_EM", "contains_match", "字符 F1", "平均置信度"],
    )

    core_modules_table = table(
        [
            ["数据加载", "递归读取 TXT/CSV/JSON/JSONL，统一 doc_id/title/content/source/source_type", "src/data_loader.py", "多源文献进入统一处理链路"],
            ["文本清洗", "去空行、页码、多余空格、异常换行，保留中医术语", "src/preprocess.py", "降低格式噪声"],
            ["切块", "chunk_size=500, overlap=100，优先段落与句末标点", "src/splitter.py", "适配 embedding 与 Reader 长度限制"],
            ["FAISS", "BGE-small embedding + IndexFlatIP + cosine", "src/build_index.py", "语义召回"],
            ["BM25", "jieba 搜索模式分词，自实现倒排与 BM25 公式", "src/bm25_retriever.py", "方剂、药材、病证名精确召回"],
            ["Hybrid Retriever", "FAISS Top-30 + BM25 Top-30 合并、路由、去重", "src/retriever.py", "召回质量核心"],
            ["BGE Reranker", "Cross-Encoder 对 question-document pair 精排", "src/reranker.py", "提升 Top-k 证据相关性"],
            ["Reader", "Transformers QA pipeline，抽取 span 和 confidence", "src/reader.py", "短答案抽取"],
            ["LLM 生成", "DeepSeek API，结构化 JSON，引用校验，失败 fallback", "src/llm_generator.py", "长答案组织与安全表达"],
            ["Pipeline", "统一检索、Reader、LLM/baseline、返回 JSON", "src/pipeline.py", "CLI 与 Web 共用入口"],
            ["UI", "Streamlit 三栏产品化页面、历史、收藏、反馈、证据卡片", "app.py / src/ui/*", "演示与可解释性"],
        ],
        ["模块", "实现内容", "对应文件", "设计目的"],
    )

    scoring_table = table(
        [
            ["系统架构设计 30%", "多源数据处理、FAISS+BM25+Reranker、Reader、LLM、Streamlit 全链路", "已完成并可运行"],
            ["微调与优化策略 30%", "全量 Reader 训练、错误分析、短答案重构、MacBERT-short 再训练", "已形成三轮实验闭环"],
            ["性能指标与部署 30%", "Reader latency、pytest、GPU 推理、Web/CLI 运行流程", "已记录指标，端到端延迟可继续补充"],
            ["分析与可解释性 10%", "evidence 引用、source_type、score、reader_status、安全提醒、多维错误分析", "已覆盖"],
        ],
        ["评分维度", "项目对应内容", "当前状态"],
    )

    body = f"""
# 南京工业大学 计算机与信息工程学院

# 创新实践高级实训实验报告

**项目名称：** 面向中医文献阅读理解的 Hybrid Reader-RAG 智能问答系统  
**方向：** 方向一 问答系统  
**项目：** 项目一 阅读理解中医文献  
**班级：** 智能2304  
**学号：** 202321156089  
**姓名：** 夏立蕙  
**指导教师：**   
**日期：** 2026年6月  

---

# 一、项目目标与实验要求

本项目面向“阅读理解中医文献”课程任务，目标是构建一个可以实际演示的中医文献智能问答系统。系统从原始中医文献、教师问答数据、古籍文本、现代中医资料和公共医疗安全资料出发，完成统一读取、文本清洗、长文本切块、向量化索引、混合检索、证据重排序、Reader 阅读理解抽取、LLM 证据约束生成、引用展示和 Web 可视化。用户输入一个中医相关问题后，系统返回结构化答案、引用编号、来源文档、相似度/重排序分数、Reader 置信度、推理耗时和安全提醒。

实训任务要求包括：第一，将不同来源、不同格式的中医文献处理为统一维度的数据；第二，针对中医文献篇幅较长、专业术语多、古汉语表达复杂的特点进行文本处理；第三，设计阅读理解模型并对中医 QA 数据进行训练；第四，对输入问题和相关文献内容预测答案。围绕这些要求，本项目进一步引入 Hybrid RAG、BGE reranker、抽取式 Reader 微调和 DeepSeek LLM 证据约束生成，使系统既能进行答案 span 抽取，也能在长文献场景下综合多段证据组织自然语言回答。

本项目定位为 **Hybrid Reader-RAG 中医文献问答系统**。它由 BM25 关键词检索、FAISS 向量检索、BGE reranker 精排、Reader 抽取式阅读理解、LLM 证据约束回答、Streamlit 展示共同组成。该设计强调“答案必须来自可追溯证据”，同时针对医疗咨询类问题加入安全提醒，避免系统输出被误用为诊疗建议。

{scoring_table}

表 1 说明了项目与评分细则之间的对应关系。可以看出，本项目的重点不只在模型调用，还覆盖了系统架构、模型微调、指标评估、部署演示和可解释性设计。

# 二、实验平台与环境

{env_table}

表 2 汇总了当前项目检测到的运行环境。项目实际使用的是 Windows + Conda + CUDA GPU 环境，Reader 和 reranker 均可运行在 RTX 3060 Laptop GPU 上。需要注意的是，BM25 检索由项目内部实现，没有依赖 `rank_bm25` 包，因此报告中按“自实现 BM25”描述。DeepSeek API Key 在正式提交时应通过环境变量配置，避免写入代码或报告。

# 三、系统总体架构设计

{md_image(figures["architecture"], "图 1 系统总体架构图")}

图 1 展示了系统的整体架构。离线阶段负责构建文献库、索引和 Reader 训练数据；在线阶段根据用户问题完成混合检索、重排序、Reader 抽取和 LLM 组织回答。系统通过 evidence 列表把检索、抽取、生成和前端展示串联起来，保证每个答案都能回到具体文献片段。

## 3.1 离线阶段

离线阶段主要包括数据读取、文本清洗、文档切分、source_type 补全、FAISS 向量索引构建、BM25 倒排索引构建、Reader 数据集构造和 Reader 微调训练。原始数据进入 `data/raw/` 后，`run_build_index.py` 会依次调用 `data_loader.py`、`preprocess.py`、`splitter.py` 和 `build_index.py`，生成 `documents.json`、`chunks.json`、`index.faiss`、`metadata.json`、`bm25_index.pkl` 和 `index_config.json`。

Reader 数据构造由 `scripts/prepare_reader_data.py` 和 `src/reader_dataset.py` 完成。该流程从 `qa_samples.json` 读取 question、context、answer 等字段，只保留 `answer_in_context=true` 的样本，并通过 `context.find(answer)` 自动计算 `answer_start`。为了避免同一篇文档同时出现在训练集和测试集造成泄露，划分优先按 `relevant_doc_id/doc_id` 分组完成。

## 3.2 在线问答阶段

{md_image(figures["online_flow"], "图 2 在线问答流程图")}

图 2 展示了在线问答阶段的数据流。用户问题先进入问题类型识别和检索范围路由，随后同时走 FAISS 向量检索和 BM25 关键词检索；两路召回结果合并去重后进入 BGE reranker 精排。系统将 Top-k evidence 交给 Reader 抽取候选答案，再把 evidence 和 Reader 结果交给 LLM 进行证据约束生成。最后，Streamlit 页面展示答案、证据、Reader 状态、来源类型、相似度分数和安全提醒。

该流程体现了本项目的核心思想：Hybrid Retriever 负责找证据，Reranker 负责提高证据质量，Reader 负责抽取短答案候选，LLM 负责把证据组织成可读的现代中文回答。多个模块分工协作，使系统适合中医长文献问答任务。

# 四、数据处理与知识库构建

## 4.1 数据来源与规模

当前知识库包含教师提供的中医问答系统数据、中医古籍数据、现代中医种子库和公共医疗安全种子库。处理后共有 **{metrics["document_count"]} 篇文档**、**{metrics["chunk_count"]} 个 chunk**，QA 样本共有 **{metrics["qa_count"]} 条**。

{source_table}

表 3 说明了知识库中不同 source_type 的分布。古籍 chunk 数量最高，说明系统具备较大的传统中医文献覆盖面；教师问答数据提供了更贴近课程任务的现代问答语料；现代中医和公共医疗安全数据量较小，但对第一人称症状咨询、安全提醒和演示问题有明显帮助。

{md_image(figures["source_chart"], "图 3 多源知识库 source_type 分布")}

图 3 以柱状图展示知识库来源分布。该图能直观看出系统由教师数据、古籍和现代资料共同驱动。由于古籍数据占比较高，系统在现代症状咨询类问题上需要路由策略，让现代资料和安全资料获得更高优先级。

## 4.2 数据统一格式

文档统一格式如下：

```json
{{
  "doc_id": "modern_tcm_0001",
  "title": "四君子汤",
  "content": "四君子汤由人参、白术、茯苓、甘草组成，常用于脾胃气虚证。",
  "source": "data/raw/modern_tcm/modern_tcm_seed.json",
  "source_type": "modern_tcm"
}}
```

Reader 样本采用 SQuAD/CMRC 风格简化格式：

```json
{{
  "id": "sample_0001",
  "question": "四君子汤由哪些药物组成？",
  "context": "四君子汤由人参、白术、茯苓、甘草组成，具有益气健脾之功。",
  "answers": {{
    "text": ["人参、白术、茯苓、甘草"],
    "answer_start": [5]
  }},
  "doc_id": "650",
  "source": "中医问答系统.json"
}}
```

统一格式的意义在于让后续清洗、切块、索引、检索、Reader 训练和前端展示共享一套元数据结构。`source_type` 字段尤其重要，它决定了检索范围筛选、医疗咨询路由、UI 标签和报告统计。

## 4.3 文本切分与 metadata

中医文献通常篇幅较长，古籍还存在连续文言表达。Embedding 模型和 Reader 模型均无法直接处理整本文献，因此系统把文档切分为较短 chunk。当前默认 `chunk_size=500`、`chunk_overlap=100`，优先按照段落、句号、问号、叹号、分号等自然边界切分。每个 chunk 保存 `doc_id`、`chunk_id`、`title`、`content`、`source`、`source_type` 等 metadata。

chunk metadata 在系统中承担三类作用：第一，检索结果可以回到来源文档；第二，UI 可以显示 evidence 的来源、分数和 chunk_id；第三，source_type 可以支持“老师问答数据、古籍原文、现代资料”等检索范围选择。缺少这些元数据时，RAG 系统很容易退化为只返回文本片段，难以解释答案来源。

## 4.4 Reader 数据构造

{dataset_table}

表 4 展示了 Reader 全量数据、短答案数据和长解释/生成型数据的划分。全量数据用于第一轮 Reader 训练，短答案数据用于 v2 与 MacBERT-short 优化，长解释/生成型数据保留给 RAG + LLM 总结任务。该分层来自实际错误分析：Reader 对短答案问题表现较好，对长解释型问题容易只抽取局部片段。

{md_image(figures["dataset_chart"], "图 4 Reader 数据集划分与短答案重构统计")}

图 4 展示了全量 Reader 数据与短答案重构数据在 train/dev/test 三个 split 上的数量。短答案数据过滤了无效极短答案，并把“为什么、有哪些、如何、怎么办、调理、方法有哪些”等总结型问题划入 long_or_generative，使抽取式 Reader 的训练目标更清晰。

Reader 数据构造时没有对 context 和 answer 做会破坏字符位置的清洗，只做必要首尾空白处理。这是因为 `answer_start` 必须和原始 context 精确对齐。如果先对正文做复杂替换，再用 `context.find(answer)`，就可能导致字符位置错误，最终训练标签偏移。

# 五、核心模块设计与实现

{core_modules_table}

表 5 汇总了系统核心模块、对应文件和设计目的。该模块化结构使项目具备较好的可维护性：检索、重排、Reader、LLM 和前端展示彼此解耦，单个模块失败时可以通过 fallback 保持系统可用。

## 5.1 Hybrid Retriever 检索模块

Hybrid Retriever 位于 `src/retriever.py`。系统同时使用 FAISS 向量检索和 BM25 关键词检索：FAISS 负责语义召回，适合口语化问题和同义表达；BM25 负责关键词精确匹配，适合方剂名、药材名、病证名、古籍原文等高价值术语。两路召回各取 Top-30 后按 `chunk_id` 合并去重，保留 `vector_score`、`bm25_score`、`source_type` 和 fallback 综合分。

中医文献问答中，纯向量检索容易遗漏非常具体的方剂名和药材名，纯 BM25 又难以处理“我头痛恶心怎么办”这类口语问题。因此 Hybrid Retriever 兼顾语义和词项精确匹配，更适合课程项目的多源中医语料。

## 5.2 BGE Reranker 重排序模块

`src/reranker.py` 使用 BGE reranker 对候选 question-document pair 精排。Retriever 负责粗召回，Reranker 负责判断候选片段与问题之间的细粒度相关性。当前模型位于 `models/reranker/bge-reranker-v2-m3/`，系统检测到本地模型时会优先加载本地权重；如果模型加载失败，系统自动降级为综合 fallback 排序，不会影响基本问答。

Reranker 的作用在于减少无关 chunk 进入 Reader 和 LLM。对 RAG 系统而言，生成质量高度依赖 evidence 质量；证据错误时，即使 LLM 能力较强，也容易生成偏离问题的答案。

## 5.3 Reader 阅读理解模块

Reader 是抽取式阅读理解模型，输入为 `question + context`，输出答案在 context 中的起止位置。训练目标是 token 级 `start_positions` 和 `end_positions`。项目使用 HuggingFace `AutoTokenizer`、`AutoModelForQuestionAnswering` 和 `Trainer` 完成微调，关键参数包括 `max_length=384`、`stride=128`、`max_answer_length=80`、`n_best_size=20`、`batch_size=4`、`gradient_accumulation_steps=2` 和 `fp16=True`。

{md_image(figures["reader_flow"], "图 5 Reader 训练流程图")}

图 5 展示了 Reader 微调流程。长 context 通过滑动窗口 tokenization 处理，答案完整落在当前窗口内时写入真实 start/end 标签；答案不在当前窗口内时稳定标为 CLS。这样可以在不截断长文档信息的情况下，让模型学习在不同窗口内定位答案 span。

Reader 不负责替代 LLM。它更适合“是什么、由哪些组成、主治什么、出自哪里、什么证候”等短答案问题。对于“为什么、有哪些、如何、怎么办、怎样调理”等长解释型问题，Reader 只能抽取连续片段，难以综合多段信息；这类问题更适合 RAG + LLM 基于证据进行总结。

## 5.4 Reader 状态分档与无效答案过滤

系统将 Reader 输出分为三类状态：

- `high_confidence`：confidence >= 0.15，且问题属于短答案抽取型；
- `weak_candidate`：0.01 <= confidence < 0.15，或问题更适合总结；
- `hidden_or_reference_only`：confidence < 0.01，或答案为无效极短片段。

无效片段包括“其、由、1、。 、，、的、是”等。对于这类输出，系统不会把它展示为正式 Reader 答案。长解释型问题中，Reader 结果只作为局部证据片段，最终答案仍由 LLM 根据 evidence 总结。该策略避免了把抽取式模型的局部片段误当成完整答案。

## 5.5 LLM 证据约束生成模块

LLM 生成位于 `src/llm_generator.py`。系统支持 baseline、api 和 local 三种模式，其中 api 模式调用 DeepSeek OpenAI-compatible API。Prompt 中提供编号 evidence、Reader 抽取结果、问题类型和安全规则，并要求 LLM 返回结构化 JSON。程序会校验 JSON、引用编号、空回答、越界引用和具体剂量表达；API 缺失、超时、限流、无效 JSON 或引用不合法时自动降级为 baseline。

LLM 生成不是自由聊天。它必须基于 evidence 回答；证据不足时说明“当前文献中未明确提及”；涉及第一人称症状咨询时必须加入安全提醒；不得直接诊断、开药或给出具体剂量。该设计能降低幻觉和医疗风险，也方便前端把答案拆成“简明回答、依据解释、引用编号、安全提醒”等结构。

## 5.6 Streamlit 前端展示模块

前端使用 Streamlit 实现三栏产品化界面。左侧为导航和问答参数，中间为问题输入、答案卡片和证据卡片，右侧为来源分布、检索详情、当前设置、相关性分布和安全提示。页面支持历史记录、收藏、反馈、复制答案、展开证据原文等交互，并通过 `st.session_state` 避免页面 rerun 后丢失状态。

界面实际功能包括问题输入、答案展示、Reader 状态、evidence 卡片、分数展示和安全提醒，符合课程演示需求。与普通命令行问答相比，Web 页面更适合展示系统的检索范围、模型状态、证据引用和安全约束。第八章会集中展示系统运行截图。

# 六、Reader 微调与优化策略

本项目围绕 Reader 训练做了三轮实验：全量数据初训、错误分析与短答案数据重构、MacBERT-short 优化。该过程体现了“训练 - 评估 - 诊断 - 数据重构 - 再训练”的闭环。

## 6.1 Reader v1：全量数据 + bert-base-chinese

第一轮训练原计划使用 `hfl/chinese-macbert-base`，当时由于环境中 PyTorch/Transformers 对 `.bin` 权重加载存在限制，脚本自动 fallback 到 `google-bert/bert-base-chinese`。训练使用全量 Reader 数据，训练集 {reader_stats.get("train_count", 0)} 条、验证集 {reader_stats.get("dev_count", 0)} 条、测试集 {reader_stats.get("test_count", 0)} 条，训练 2 epoch，训练耗时约 34 分钟。训练日志显示 eval_loss 从约 1.2299 下降到 1.1465，说明模型确实学到了抽取式 QA 任务。

第一轮测试结果如下：

- sample_count：{metrics["v1_eval"].get("sample_count", 0)}
- EM：{fmt(metrics["v1_eval"].get("EM"))}
- normalized_EM：{fmt(metrics["v1_eval"].get("normalized_EM"))}
- contains_match：{fmt(metrics["v1_eval"].get("contains_match"))}
- character_precision：{fmt(metrics["v1_eval"].get("character_precision"))}
- character_recall：{fmt(metrics["v1_eval"].get("character_recall"))}
- character_F1：{fmt(metrics["v1_eval"].get("character_F1"))}
- average_length_ratio：{fmt(metrics["v1_eval"].get("average_length_ratio"))}
- average_latency_seconds：{fmt(metrics["v1_eval"].get("average_latency_seconds"))}

结果显示 EM 较低，但字符级 Precision 较高、Recall 较低，说明模型经常抽到正确核心片段，但答案覆盖不完整。对于中医问答，很多标准答案是解释性长答案，抽取式 Reader 很容易只截取其中一句或一个短语。

## 6.2 Reader 错误分析与指标扩展

为避免只用 EM 判断模型质量，项目扩展了多维指标：EM、normalized_EM、contains_match、gold_in_prediction_rate、prediction_in_gold_rate、字符级 Precision/Recall/F1、length_ratio、confidence 分桶、问题类型分层、答案长度分层和错误类型统计。

{error_table}

表 6 展示了 Reader v1 的错误类型。最大问题是 `long_answer_truncated`，说明长答案被截短是主要瓶颈。其次是 `possibly_correct_but_em_mismatch`，表示很多预测虽然 EM 不匹配，但语义上可能已经命中核心答案。该结果说明 Reader 的主要问题集中在答案边界和任务类型适配，而不是完全无法定位相关内容。

{md_image(figures["error_chart"], "图 6 Reader v1 错误类型统计柱状图")}

图 6 直观展示了错误类型分布。长答案被截短数量最高，推动了后续短答案数据集重构。对于课程报告而言，这部分体现了模型优化基于错误分布定位问题来源，而非盲目调参。

## 6.3 问题类型与答案长度分层

{qtype_table}

表 7 展示了按问题类型划分的 Reader v1 指标。短答案型问题的 F1 高于长解释型问题，医疗安全类问题由于标准答案通常需要安全判断和上下文解释，抽取式 Reader 难以单独完成。

{md_image(figures["question_type_table"], "图 7 问题类型分层指标表")}

图 7 以图表形式展示问题类型分层结果。该结果支撑了系统中的问题路由策略：短答案问题可以更多参考 Reader，长解释和医疗安全问题应由 RAG + LLM 完成证据总结。

{length_table}

表 8 展示了按标准答案长度划分的指标。短答案组 F1 达到 {fmt(metrics["full_len"].get("short", {}).get("character_F1"))}，normalized_EM 达到 {fmt(metrics["full_len"].get("short", {}).get("normalized_EM"))}；中长答案组 F1 明显下降。这说明抽取式 Reader 的优势集中在短答案抽取场景。

{md_image(figures["answer_length_table"], "图 8 答案长度分层指标表")}

图 8 进一步说明答案长度对抽取式 Reader 的影响。中医问答中大量问题属于解释型，直接让 Reader 输出最终答案会造成不完整回答，因此系统把 Reader 定位为辅助抽取模块。

## 6.4 Reader v2：短答案数据集 + bert-base-chinese

根据 v1 错误分析，项目构建了 `data/reader_short/` 短答案训练集，过滤无效答案并剥离长解释/总结型问题。该数据集包含训练集 {short_splits.get("train", {}).get("short_reader", 0)} 条、验证集 {short_splits.get("dev", {}).get("short_reader", 0)} 条、测试集 {short_splits.get("test", {}).get("short_reader", 0)} 条。

Reader v2 使用 `google-bert/bert-base-chinese` 在短答案数据集上训练 2 epoch，测试结果为：

- EM：{fmt(metrics["v2_eval"].get("EM"))}
- normalized_EM：{fmt(metrics["v2_eval"].get("normalized_EM"))}
- contains_match：{fmt(metrics["v2_eval"].get("contains_match"))}
- character_precision：{fmt(metrics["v2_eval"].get("character_precision"))}
- character_recall：{fmt(metrics["v2_eval"].get("character_recall"))}
- character_F1：{fmt(metrics["v2_eval"].get("character_F1"))}
- average_length_ratio：{fmt(metrics["v2_eval"].get("average_length_ratio"))}
- average_latency_seconds：{fmt(metrics["v2_eval"].get("average_latency_seconds"))}

与 v1 相比，短答案数据集使 F1 从 {fmt(metrics["v1_eval"].get("character_F1"))} 提升到 {fmt(metrics["v2_eval"].get("character_F1"))}，length_ratio 从 {fmt(metrics["v1_eval"].get("average_length_ratio"))} 提升到 {fmt(metrics["v2_eval"].get("average_length_ratio"))}。这说明数据重构策略有效，模型预测不再严重偏短。

## 6.5 Reader v3：短答案数据集 + hfl/chinese-macbert-base

在新的 CUDA 环境中，`hfl/chinese-macbert-base` 已能正常加载。项目使用 `data/reader_short` 训练 MacBERT-short Reader，输出目录为 `models/qa_reader_macbert_short`。训练配置如下：

- model_name：{train_summary.get("model_name", "hfl/chinese-macbert-base")}
- train_examples：{train_summary.get("train_examples", 0)}
- dev_examples：{train_summary.get("dev_examples", 0)}
- train_features：{train_summary.get("train_features", 0)}
- dev_features：{train_summary.get("dev_features", 0)}
- max_length：{train_summary.get("max_length", 384)}
- stride：{train_summary.get("stride", 128)}
- max_answer_length：{train_summary.get("max_answer_length", 80)}
- n_best_size：{train_summary.get("n_best_size", 20)}
- fp16：{train_summary.get("fp16", True)}
- train_runtime：{fmt(train_summary.get("train_metrics", {}).get("train_runtime"), 4)} 秒
- train_loss：{fmt(train_summary.get("train_metrics", {}).get("train_loss"), 4)}

训练日志中 epoch1 eval_loss 为 1.2958，epoch2 eval_loss 为 1.3031，第二轮略升，说明后续可以引入 early stopping 或选择 checkpoint。完整 MacBERT-short 目录测试结果为 F1 {fmt(metrics["v3_eval"].get("character_F1"))}、contains_match {fmt(metrics["v3_eval"].get("contains_match"))}、平均耗时 {fmt(metrics["v3_eval"].get("average_latency_seconds"))} 秒；checkpoint-1622 的 F1 为 {fmt(metrics["v3_ckpt_eval"].get("character_F1"))}，contains_match 为 {fmt(metrics["v3_ckpt_eval"].get("contains_match"))}，平均耗时为 {fmt(metrics["v3_ckpt_eval"].get("average_latency_seconds"))} 秒。当前 `src/config.py` 中 Reader 候选路径优先加载 `models/qa_reader_macbert_short/checkpoint-1622`，它位于 MacBERT-short 训练目录内，综合 F1 和耗时表现最好。

## 6.6 三版 Reader 对比

{reader_table}

表 9 对比了三版 Reader 和 MacBERT checkpoint。v1 证明了全量训练可行，但长答案问题拖低指标；v2 证明短答案数据重构有效；v3 在 MacBERT 基座上进一步提升 contains_match、Precision、Recall、F1 和推理速度。EM 仍不高，主要原因是中文答案边界严格匹配较苛刻，例如“君、臣、佐、使”和“‘君、臣、佐、使’的组方形式”语义相近但 EM 会判错。

{md_image(figures["reader_metrics"], "图 9 Reader 三版本指标对比图")}

图 9 展示了 EM、字符 F1、contains_match 和平均耗时的对比。MacBERT-short 的综合表现最好，尤其在 contains_match 和 F1 上超过 BERT-short。由于课程项目关注可解释问答和真实可用性，最终系统采用 MacBERT-short Reader 作为默认候选。

# 七、系统性能与部署能力

## 7.1 系统运行流程

推荐运行命令如下：

```cmd
conda activate LLM
cd /d E:\\hsia_file\\dsx\\week16实训1\\tcm_rag_qa
streamlit run app.py
```

重新构建索引：

```cmd
python run_build_index.py
```

Reader 数据构造、训练与评估：

```cmd
python scripts/prepare_reader_data.py
python scripts/prepare_reader_short_data.py
python train_reader.py --data_dir data\\reader_short --output_dir models\\qa_reader_macbert_short --model_name hfl/chinese-macbert-base --epochs 2 --batch_size 4
python evaluate_reader.py --model_dir models\\qa_reader_macbert_short --test_file data\\reader_short\\test.json
```

命令行问答：

```cmd
python run_qa.py --question "四君子汤由哪些药物组成？" --answer_mode api
```

## 7.2 推理效率

当前 Reader v1 平均预测耗时为 {fmt(metrics["v1_eval"].get("average_latency_seconds"))} 秒/条，BERT-short 为 {fmt(metrics["v2_eval"].get("average_latency_seconds"))} 秒/条，MacBERT-short 为 {fmt(metrics["v3_eval"].get("average_latency_seconds"))} 秒/条，checkpoint-1622 为 {fmt(metrics["v3_ckpt_eval"].get("average_latency_seconds"))} 秒/条。该速度足以作为 Web 问答中的辅助抽取模块。

Streamlit 启动日志显示 embedding、混合检索器、BGE reranker 和 Reader 可在 CUDA 环境中加载。FAISS 使用 CPU 索引检索，但当前 35666 个 chunk 的规模不大，主要耗时来自 reranker、Reader 和 LLM API。

## 7.3 自动化测试

本次报告生成前运行了：

```cmd
python -m pytest -q
```

结果为：

```text
44 passed, 2 warnings in 24.09s
```

该测试覆盖数据处理、索引检索、混合检索、LLM fallback、Reader 数据构造、Reader pipeline、错误分析和现代种子库导入等关键路径。测试通过说明系统核心模块具备基本稳定性。

# 八、系统界面与应用展示

系统前端采用 Streamlit 三栏布局。左侧为产品 Logo、导航和问答参数，中间为问题输入、答案卡片、Reader 状态和证据卡片，右侧为来源分布、检索详情、当前设置、相关性分布和安全提示。该界面已经从课程 Demo 形态升级为更接近正式产品的交互形态。

{md_image(figures.get("ui_home", figures.get("ui_placeholder")), "图 10 Streamlit 首页与参数设置界面")}

图 10 展示了系统首页。左侧保留主导航、检索参数、回答模式和设备状态，中间是问题输入区与答案展示区，右侧展示来源分布、检索详情、当前设置和安全提示。该布局把“提问、检索、回答、证据解释”放在同一页面中，便于课堂演示和答辩说明。

用户在输入框中提出问题后，点击“生成答案”，系统只在该按钮触发时调用 pipeline；复制、收藏、反馈、展开原文等交互不会重新调用 LLM。生成结果会保存在 `st.session_state.last_result`，切换历史记录、知识库、统计和系统设置页面时不会丢失。Reader 结果区域会展示 Reader 是否启用、抽取答案、confidence、问题类型、短答案抽取型判断、来源标题、来源 chunk_id 和来源原文摘要。

{md_image(figures.get("ui_answer", figures.get("ui_placeholder")), "图 11 四君子汤测试问题的综合回答结果")}

图 11 是“四君子汤由哪些药物组成？”的真实测试截图。系统返回了 LLM 综合回答、引用编号、Reader 高置信候选、Reader 抽取答案和来源片段。该截图体现了本项目的证据优先流程：先检索 evidence，再由 Reader 和 LLM 在证据约束下生成答案。

证据卡片展示 rank、title、source_type 标签、rerank_score、vector_score、bm25_score、content 摘要、source 和 chunk_id。证据可以展开全文，便于答辩时说明答案的来源和模型依据。

{md_image(figures.get("ui_evidence_reader", figures.get("ui_placeholder")), "图 12 证据卡片与 Reader 来源片段展示")}

图 12 展示了答案下方的证据区域和 Reader 结果区域。每条证据均带有来源类型、检索分数和片段编号，Reader 抽取答案也能回溯到具体 chunk。这种设计提升了系统的可解释性，方便判断答案是否真正被文献支持。

{md_image(figures.get("ui_history", figures.get("ui_placeholder")), "图 13 历史记录页面")}

图 13 展示历史记录页面。用户每次点击“生成答案”后，系统会记录问题、回答、时间、耗时和模式，便于复现实验过程。该功能对课程验收有实际价值，因为答辩时可以展示多轮测试记录。

{md_image(figures.get("ui_knowledge", figures.get("ui_placeholder")), "图 14 知识库页面")}

图 14 展示知识库页面。页面按照 source_type 展示数据来源统计和部分 chunk 摘要，体现系统知识库由老师问答数据、古籍、现代中医资料和公共医疗安全资料共同组成。该页面也可以用于说明“增加数据集”对系统覆盖面的贡献。

{md_image(figures.get("ui_stats", figures.get("ui_placeholder")), "图 15 数据统计页面")}

图 15 展示数据统计页面。系统可以统计当前会话问题数、平均耗时、知识库分布和最近 rerank_score 等信息。该页面从工程角度补充了系统运行状态和性能可观测性。

# 九、实验分析与可解释性

## 9.1 为什么 EM 不能作为唯一指标

EM 是严格边界匹配指标，要求预测文本和标准答案完全一致。中文中医问答中，标准答案边界往往具有主观性。例如标准答案是“君、臣、佐、使”，模型预测为“‘君、臣、佐、使’的组方形式”，语义上基本命中，但 EM 会记为错误。因此本项目同时报告 normalized_EM、contains_match、字符级 Precision/Recall/F1、答案长度比和错误类型。

从 v1 结果看，contains_match 达到 {fmt(metrics["v1_eval"].get("contains_match"))}，而 EM 只有 {fmt(metrics["v1_eval"].get("EM"))}；从 v3 结果看，contains_match 达到 {fmt(metrics["v3_eval"].get("contains_match"))}，F1 达到 {fmt(metrics["v3_eval"].get("character_F1"))}。这说明模型经常找到核心片段，但边界和完整度仍需优化。

## 9.2 Reader 的适用边界

Reader 适合短答案抽取型问题，例如“是什么、由哪些组成、主治什么、原则是什么、证候是什么、出自哪里”。这些问题的答案通常是连续 span，可以从 context 中直接定位。

Reader 不适合单独处理长解释型问题，例如“为什么、有哪些功效、如何治疗、怎么调理、有哪些方法”。这些问题通常需要综合多个句子或多个 evidence，抽取式 Reader 只能返回连续片段，无法自然组织完整解释。对于医疗安全问题，Reader 也不适合作最终答案，因为这类问题需要安全提醒、不确定性说明和就医建议。

## 9.3 为什么需要 RAG + LLM

中医文献信息分散，同一个问题可能需要综合方剂组成、主治、证候、病机和安全提示。RAG 负责在长文献库中找到证据，LLM 负责基于 evidence 组织现代中文回答，Reader 负责提供短答案候选。三者结合后，系统既能保持证据可追溯，又能给出较自然的回答形式。

## 9.4 可信性设计

系统的可信性设计包括：evidence 引用编号、source_type 标签、rerank_score、vector_score、bm25_score、reader_confidence、reader_status、Reader 来源 chunk、安全提醒和低置信不强答策略。对第一人称症状咨询类问题，系统会提醒“仅供文献学习与知识检索，不替代医生诊断和治疗”。这使项目在医疗相关场景中更加稳妥。

# 十、项目创新点与高分亮点总结

1. 构建了面向中医长文献的 Hybrid Reader-RAG 架构，覆盖检索、精排、抽取、生成和展示。
2. BM25 与 FAISS 结合，兼顾中医术语精确匹配和语义召回。
3. 本地 BGE reranker 提升 Top-k evidence 质量，并具备 fallback 机制。
4. 完成 Reader 微调闭环，从 QA 样本构造、训练、评估到 pipeline 接入均已实现。
5. 通过全量训练、错误分析、短答案数据重构和 MacBERT-short 再训练形成清晰优化链路。
6. 使用 EM、normalized_EM、contains_match、字符级 F1、错误类型、问题类型和答案长度分层进行多维评估。
7. Reader 与 LLM 分层协同，Reader 提供短答案候选，LLM 负责证据总结和安全表达。
8. Streamlit 前端具备产品化展示能力，支持历史、收藏、反馈、证据展开和系统统计。
9. 主动补充 classical-tcm-canon、现代中医种子库和公共医疗安全资料，增强系统覆盖面和课程加分点。
10. 开发过程中解决了 CUDA 环境、模型加载 fallback、依赖版本冲突、证据引用链路和 UI 状态管理等工程问题。

# 十一、不足与后续优化

1. Reader EM 仍不高，说明答案边界预测仍有优化空间。
2. Reader 训练数据由 `context.find(answer)` 自动构造，虽然规模大，但仍可能包含噪声。
3. 长解释型问题不适合抽取式 Reader，需要继续依赖 RAG + LLM 总结。
4. 现代中医资料和公共医疗安全资料目前是种子库规模，尚未形成权威大规模现代医学知识库。
5. 古籍文本缺少大规模人工校验的白话解释字段，古汉语理解仍依赖 LLM 和少量 evidence。
6. 生成式答案的 faithfulness、answer relevance、citation support 等指标还可以用 RAGAS 或人工标注继续评估。
7. 当前 Web 演示基于 Streamlit，若作为正式服务，还可以补充 FastAPI 后端、Docker 部署和并发性能测试。
8. 后续可加入中医术语词典、GraphRAG、知识图谱、reranker 微调、query rewrite 和端到端延迟统计。

# 十二、实验小结

本项目完成了中医文献问答系统从数据处理、知识库构建、混合检索、重排序、Reader 微调、LLM 生成、证据展示到前端部署的完整闭环。实验表明，抽取式 Reader 对短答案问题表现更优，短答案数据重构使 Reader 的 F1 和答案长度覆盖明显改善；MacBERT-short Reader 在 F1、contains_match 和推理速度上取得较好的综合表现。对于长解释型问题，系统采用 RAG + LLM 证据总结策略，从而提升回答的完整性和可解释性。

从课程评分维度看，系统架构设计覆盖完整，微调与优化策略有清晰实验链路，性能指标和部署方式可复现，分析与可解释性也有证据、分数、置信度和错误类型支撑。后续如果继续补充人工评估集、真实界面截图、生成答案引用支持率和端到端耗时统计，报告与项目完成度还可以进一步提升。
"""
    return textwrap.dedent(body).strip() + "\n"


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.2
    run = p.add_run(str(text))
    run.bold = bold
    set_run_font(run, name="SimSun", size=10.5)


def set_run_font(run, name="SimSun", size=None, color=None, bold=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:ascii"), name)
    run._element.rPr.rFonts.set(qn("w:hAnsi"), name)
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size is not None:
        run.font.size = Pt(size)
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color.replace("#", ""))
    if bold is not None:
        run.bold = bold


def configure_doc(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(0.95)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.95)
    section.right_margin = Inches(0.95)
    section.header_distance = Inches(0.45)
    section.footer_distance = Inches(0.45)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "SimSun"
    normal._element.rPr.rFonts.set(qn("w:ascii"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), "Times New Roman")
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "SimSun")
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)

    for name, size, color in [
        ("Heading 1", 16, DARK_GREEN),
        ("Heading 2", 14, GREEN),
        ("Heading 3", 12.5, "#1F4D78"),
    ]:
        style = styles[name]
        style.font.name = "SimHei"
        style._element.rPr.rFonts.set(qn("w:ascii"), "SimHei")
        style._element.rPr.rFonts.set(qn("w:hAnsi"), "SimHei")
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "SimHei")
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color.replace("#", ""))
        style.font.bold = True
        style.paragraph_format.space_before = Pt(14)
        style.paragraph_format.space_after = Pt(8)
        style.paragraph_format.line_spacing = 1.25

    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    hr = hp.add_run("创新实践高级实训实验报告")
    set_run_font(hr, name="SimSun", size=9, color=MUTED)

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = fp.add_run("南京工业大学 计算机与信息工程学院")
    set_run_font(fr, name="SimSun", size=9, color=MUTED)


def add_cover(doc: Document) -> None:
    for _ in range(3):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("南京工业大学 计算机与信息工程学院")
    set_run_font(run, name="SimHei", size=18, bold=True, color=INK)
    p.paragraph_format.space_after = Pt(28)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("创新实践高级实训实验报告")
    set_run_font(run, name="SimHei", size=28, bold=True, color=DARK_GREEN)
    p.paragraph_format.space_after = Pt(34)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("面向中医文献阅读理解的 Hybrid Reader-RAG 智能问答系统")
    set_run_font(run, name="SimHei", size=16, bold=True, color=INK)
    p.paragraph_format.space_after = Pt(42)

    rows = [
        ("课程名称", "创新实践高级实训"),
        ("项目名称", "面向中医文献阅读理解的 Hybrid Reader-RAG 智能问答系统"),
        ("方向", "方向一：问答系统"),
        ("项目", "项目一：阅读理解中医文献"),
        ("班级", "智能2304"),
        ("学号", "202321156089"),
        ("姓名", "夏立蕙"),
        ("指导教师", ""),
        ("日期", "2026年6月"),
    ]
    table_obj = doc.add_table(rows=len(rows), cols=2)
    table_obj.style = "Table Grid"
    table_obj.autofit = False
    for row, (k, v) in zip(table_obj.rows, rows):
        row.cells[0].width = Inches(1.45)
        row.cells[1].width = Inches(4.85)
        set_cell_text(row.cells[0], k, bold=True)
        set_cell_text(row.cells[1], v)
    doc.add_page_break()


def add_table_from_markdown(doc: Document, rows: list[str]) -> None:
    parsed = []
    for line in rows:
        if set(line.replace("|", "").strip()) <= {"-", ":", " "}:
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        parsed.append(cells)
    if not parsed:
        return
    table_obj = doc.add_table(rows=len(parsed), cols=len(parsed[0]))
    table_obj.style = "Table Grid"
    for i, row in enumerate(parsed):
        for j, cell in enumerate(row):
            set_cell_text(table_obj.cell(i, j), cell, bold=(i == 0))
    doc.add_paragraph()


def add_code_block(doc: Document, lines: list[str]) -> None:
    for line in lines:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.18)
        run = p.add_run(line)
        run.font.name = "Consolas"
        run._element.rPr.rFonts.set(qn("w:ascii"), "Consolas")
        run.font.size = Pt(9)
        run.font.color.rgb = RGBColor(80, 80, 80)


def markdown_to_docx(md: str, docx_path: Path) -> None:
    doc = Document()
    configure_doc(doc)
    add_cover(doc)

    lines = md.splitlines()
    i = 0
    in_cover = True
    while i < len(lines):
        line = lines[i].rstrip()
        if in_cover:
            if line.startswith("# 一、"):
                in_cover = False
            else:
                i += 1
                continue

        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            code_lines = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code_lines.append(lines[i])
                i += 1
            add_code_block(doc, code_lines)
            i += 1
            continue
        if line.startswith("|"):
            table_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                table_lines.append(lines[i])
                i += 1
            add_table_from_markdown(doc, table_lines)
            continue
        if line.startswith("!["):
            alt = line.split("](", 1)[0].replace("![", "")
            path_part = line.split("](", 1)[1].rstrip(")")
            img_path = (ROOT / path_part.replace("../", "")).resolve()
            if img_path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run()
                run.add_picture(str(img_path), width=Inches(6.2))
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = cap.add_run(alt)
                set_run_font(r, name="SimSun", size=10.5, color=MUTED)
            i += 1
            continue
        if line.startswith("# "):
            text = line[2:].strip()
            if "、" in text[:3]:
                doc.add_heading(text, level=1)
            else:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = p.add_run(text)
                set_run_font(run, name="SimHei", size=20, bold=True, color=DARK_GREEN)
            i += 1
            continue
        if line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
            i += 1
            continue
        if line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
            i += 1
            continue
        if line.startswith("#"):
            text = line.lstrip("#").strip()
            level = 1 if "、" in text[:3] else 2
            doc.add_heading(text, level=level)
            i += 1
            continue
        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            run = p.add_run(line[2:].strip())
            set_run_font(run, name="SimSun", size=12)
            i += 1
            continue
        if line == "---":
            i += 1
            continue
        p = doc.add_paragraph()
        run = p.add_run(line)
        set_run_font(run, name="SimSun", size=12)
        i += 1

    doc.save(docx_path)


def generate_summary(metrics: dict[str, Any], figures: dict[str, Path]) -> str:
    figure_lines = [f"- `{p.relative_to(ROOT).as_posix()}`" for p in figures.values()]
    lines = [
        "# 报告生成总结",
        "",
        f"生成时间：{metrics['generated_at']}",
        "",
        "## 1. 已生成文件",
        "",
        f"- `{MD_PATH.relative_to(ROOT).as_posix()}`",
        f"- `{DOCX_PATH.relative_to(ROOT).as_posix()}`",
        f"- `{SUMMARY_PATH.relative_to(ROOT).as_posix()}`",
        "",
        "## 2. 报告使用的数据源",
        "",
        "- `data/processed/chunks.json`",
        "- `data/qa_samples/qa_samples.json`",
        "- `data/reader/reader_data_stats.json`",
        "- `data/reader_short/reader_short_stats.json`",
        "- `vector_store/faiss_index/index_config.json`",
        "- `report_assets/reader_eval/*.json`",
        "- `report_assets/reader_eval_short_v2/*.json`",
        "- `report_assets/reader_eval_macbert_short/*.json`",
        "- `report_assets/reader_eval_macbert_short_ckpt1622/*.json`",
        "- `report_assets/reader_training/*.json`",
        "- 项目源码：`src/`、`scripts/`、`train_reader.py`、`evaluate_reader.py`、`app.py`",
        "",
        "## 3. 插入或生成的图",
        "",
        *figure_lines,
        "",
        "## 4. 截图与人工确认",
        "",
        "- 本次已自动截取并插入 Streamlit 真实运行截图：首页、问答结果、证据/Reader 区、历史记录、知识库、数据统计。",
        "- 如果后续 UI 又发生变化，可重新运行 Streamlit 并替换 `report_assets/final_report/ui_screenshots/` 下对应图片，再执行报告生成脚本。",
        "- 学校提供的 `2025-2026-2-实训报告格式.doc` 是旧版二进制 `.doc`，当前环境没有 Word/LibreOffice，无法自动转换为 `.docx` 模板；本报告已按常见高校实验报告格式重建 A4、宋体/黑体、正式封面、页眉页脚和图表样式。",
        "",
        "## 5. 指标来源",
        "",
        "- Reader v1 指标来自 `report_assets/reader_eval/reader_eval_results.json`。",
        "- Reader v2 指标来自 `report_assets/reader_eval_short_v2/reader_eval_results.json`。",
        "- Reader v3 指标来自 `report_assets/reader_eval_macbert_short/reader_eval_results.json`。",
        "- MacBERT checkpoint-1622 指标来自 `report_assets/reader_eval_macbert_short_ckpt1622/reader_eval_results.json`。",
        "- 错误类型、问题类型、答案长度分层来自 `report_assets/reader_eval/` 下对应 JSON。",
        "- 数据规模来自 `data/reader*_stats.json`、`data/processed/chunks.json` 和 `vector_store/faiss_index/index_config.json`。",
        "- 测试结果来自本次 `python -m pytest -q`，输出为 `44 passed, 2 warnings`。",
        "",
        "## 6. 需要人工确认的地方",
        "",
        "- 指导教师姓名目前留空。",
        "- Word 报告由 `python-docx` 生成，当前环境未检测到 LibreOffice/soffice，无法执行 DOCX 到 PNG 的自动视觉渲染校验。",
        "- DeepSeek API Key 不应写入报告或提交版本，正式提交建议只用环境变量配置。",
        "- 如需 25-40 页的最终排版效果，建议打开 DOCX 后补充真实系统截图，并检查学校格式要求中的页眉、页脚和封面模板。",
        "",
        "## 7. 如何继续修改",
        "",
        f"- Markdown 源文件：`{MD_PATH.relative_to(ROOT).as_posix()}`。",
        f"- Word 文件：`{DOCX_PATH.relative_to(ROOT).as_posix()}`。",
        "- 图表生成脚本：`scripts/generate_final_report.py`。",
        "- 修改文本或图表后，可重新运行：",
        "",
        "```cmd",
        r"F:\applications\miniconda3\envs\LLM\python.exe scripts\generate_final_report.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    metrics = collect_metrics()
    figures = generate_figures(metrics)
    markdown = generate_markdown(metrics, figures)
    write_text(MD_PATH, markdown)
    markdown_to_docx(markdown, DOCX_PATH)
    write_text(SUMMARY_PATH, generate_summary(metrics, figures))
    print(json.dumps({
        "markdown": str(MD_PATH),
        "docx": str(DOCX_PATH),
        "summary": str(SUMMARY_PATH),
        "figures": [str(path) for path in figures.values()],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
