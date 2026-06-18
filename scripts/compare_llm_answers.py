"""Compare baseline and DeepSeek answers for the fixed acceptance questions."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import TCMQAPipeline
from src.utils import write_json


QUESTIONS = (
    "偏头痛怎么办？",
    "道地药材是什么意思？",
    "产后恶露不绝可以用什么方？",
    "《黄帝内经》里如何解释五行相胜？",
    "吴茱萸汤出自哪里？",
)


def _result_summary(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "answer": result["answer"],
        "structured_answer": result.get("structured_answer", {}),
        "answer_mode_requested": result.get("answer_mode_requested"),
        "answer_mode_used": result.get("answer_mode_used"),
        "fallback_reason": result.get("fallback_reason", ""),
        "safety_notice": result.get("safety_notice", ""),
        "latency": result["latency"],
        "evidence": [
            {
                "title": item.get("title"),
                "source": item.get("source"),
                "source_type": item.get("source_type"),
                "chunk_id": item.get("chunk_id"),
                "citation_id": item.get("citation_id"),
                "rerank_score": item.get("rerank_score"),
                "content": item.get("content"),
            }
            for item in result.get("evidence", [])
        ],
    }


def _write_markdown(records: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# DeepSeek LLM 生成式 RAG 阶段验收报告",
        "",
        "对比模式：现有 baseline 与 DeepSeek API 综合回答。API 失败时系统自动降级，"
        "报告会记录实际回答模式与降级原因。",
        "",
    ]
    for index, record in enumerate(records, start=1):
        baseline = record["baseline"]
        llm = record["llm"]
        lines.extend(
            [
                f"## {index}. {record['question']}",
                "",
                "### Baseline 答案",
                "",
                baseline["answer"],
                "",
                f"- 推理耗时：`{baseline['latency']}` 秒",
                f"- 安全提醒：{baseline['safety_notice'] or '无'}",
                "",
                "### LLM 答案",
                "",
                llm["answer"],
                "",
                f"- 实际回答模式：`{llm['answer_mode_used']}`",
                f"- 降级原因：{llm['fallback_reason'] or '无'}",
                f"- 推理耗时：`{llm['latency']}` 秒",
                f"- 安全提醒：{llm['safety_notice'] or '无'}",
                "",
                "### 引用依据",
                "",
            ]
        )
        if not llm["evidence"]:
            lines.append("- 无有效引用")
        for evidence_index, evidence in enumerate(llm["evidence"], start=1):
            citation_id = evidence.get("citation_id") or evidence_index
            lines.append(
                f"- [{citation_id}] {evidence['title']} | "
                f"`{evidence['source_type']}` | `{evidence['chunk_id']}`"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="对比 baseline 与 DeepSeek LLM 回答")
    parser.add_argument(
        "--output_json",
        type=Path,
        default=PROJECT_ROOT / "report_assets" / "llm_generation_comparison.json",
    )
    parser.add_argument(
        "--output_report",
        type=Path,
        default=PROJECT_ROOT
        / "report_assets"
        / "LLM_GENERATION_ACCEPTANCE_REPORT.md",
    )
    args = parser.parse_args()

    pipeline = TCMQAPipeline()
    records: list[dict[str, Any]] = []
    for question in QUESTIONS:
        baseline = pipeline.answer(question, mode="rag", answer_mode="baseline")
        llm = pipeline.answer(question, mode="rag", answer_mode="api")
        records.append(
            {
                "question": question,
                "baseline": _result_summary(baseline),
                "llm": _result_summary(llm),
            }
        )
        print(
            f"{question} | baseline={baseline['latency']}s | "
            f"llm={llm['latency']}s | used={llm['answer_mode_used']}"
        )

    write_json(records, args.output_json)
    _write_markdown(records, args.output_report)
    print(f"JSON: {args.output_json}")
    print(f"报告: {args.output_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
