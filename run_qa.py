"""Command-line question answering interface."""

from __future__ import annotations

import argparse
import json
import sys

from src.config import DEFAULT_SETTINGS
from src.pipeline import TCMQAPipeline


def parse_args() -> argparse.Namespace:
    """Parse question-answering arguments."""

    parser = argparse.ArgumentParser(description="中医文献智能问答")
    parser.add_argument("--question", required=True, help="待回答的问题")
    parser.add_argument("--top_k", type=int, default=DEFAULT_SETTINGS.top_k)
    parser.add_argument(
        "--score_threshold", type=float, default=DEFAULT_SETTINGS.score_threshold
    )
    parser.add_argument("--mode", choices=("rag", "reader"), default="rag")
    parser.add_argument(
        "--answer_mode",
        choices=("baseline", "api", "local"),
        default=DEFAULT_SETTINGS.llm_mode,
        help="RAG 回答方式：baseline/api/local",
    )
    parser.add_argument(
        "--search_scope",
        choices=("all", "teacher", "classical", "modern"),
        default="all",
        help="检索范围：all/teacher/classical/modern",
    )
    parser.add_argument(
        "--no_reranker",
        action="store_true",
        help="禁用 BGE reranker，直接使用混合检索 fallback 排序",
    )
    return parser.parse_args()


def main() -> int:
    """Run one question and print the unified JSON response."""

    args = parse_args()
    try:
        pipeline = TCMQAPipeline()
        result = pipeline.answer(
            args.question,
            mode=args.mode,
            top_k=args.top_k,
            score_threshold=args.score_threshold,
            search_scope=args.search_scope,
            use_reranker=not args.no_reranker,
            answer_mode=args.answer_mode,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if not result.get("message", "").startswith("检索失败") else 1
    except Exception as exc:
        print(f"问答系统启动失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
