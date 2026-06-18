"""Build a Reader-v2 short-answer dataset from prepared Reader data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_SETTINGS  # noqa: E402
from src.reader_error_analysis import (  # noqa: E402
    classify_question_type,
    is_invalid_prediction,
    normalize_answer_zh,
)
from src.utils import read_json, write_json  # noqa: E402


def _answer_text(example: dict[str, Any]) -> str:
    answers = example.get("answers") or {}
    texts = answers.get("text") or []
    return str(texts[0] if texts else "")


def _answer_start(example: dict[str, Any]) -> int | None:
    answers = example.get("answers") or {}
    starts = answers.get("answer_start") or []
    if not starts:
        return None
    try:
        return int(starts[0])
    except (TypeError, ValueError):
        return None


def _load_split(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    payload = read_json(path)
    if not isinstance(payload, list):
        raise ValueError(f"Reader split 必须是 JSON 数组: {path}")
    return [item for item in payload if isinstance(item, dict)]


def _classify_keep(
    example: dict[str, Any],
    min_answer_len: int,
    max_answer_len: int,
    filter_ambiguous: bool,
) -> tuple[str, dict[str, Any]]:
    answer = _answer_text(example).strip()
    answer_norm = normalize_answer_zh(answer)
    context = str(example.get("context", ""))
    answer_start = _answer_start(example)
    question_type = classify_question_type(str(example.get("question", "")))
    occurrence_count = context.count(answer) if answer else 0
    meta = {
        "answer_norm": answer_norm,
        "answer_length": len(answer_norm),
        "question_type": question_type,
        "occurrence_count": occurrence_count,
    }

    if answer_start is None:
        return "missing_answer_start", meta
    if not answer_norm or is_invalid_prediction(answer):
        return "invalid_answer", meta
    if len(answer_norm) < min_answer_len:
        return "too_short_answer", meta
    if len(answer_norm) > max_answer_len:
        return "long_or_generative", meta
    if question_type in {"long_explanation", "medical_safety"}:
        return "long_or_generative", meta
    if filter_ambiguous and occurrence_count > 1:
        return "ambiguous_filtered", meta
    return "short_reader", meta


def build_reader_short_data(
    data_dir: Path | str = DEFAULT_SETTINGS.reader_data_dir,
    output_dir: Path | str = DEFAULT_SETTINGS.project_root / "data" / "reader_short",
    long_output_dir: Path | str = DEFAULT_SETTINGS.project_root / "data" / "reader_long_or_generative",
    min_answer_len: int = 2,
    max_answer_len: int = 80,
    filter_ambiguous: bool = False,
) -> dict[str, Any]:
    """Create short-answer Reader data and long/generative holdout data."""

    source_dir = Path(data_dir)
    short_dir = Path(output_dir)
    long_dir = Path(long_output_dir)
    short_dir.mkdir(parents=True, exist_ok=True)
    long_dir.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {
        "source_dir": str(source_dir),
        "output_dir": str(short_dir),
        "long_output_dir": str(long_dir),
        "min_answer_len": min_answer_len,
        "max_answer_len": max_answer_len,
        "filter_ambiguous": filter_ambiguous,
        "splits": {},
        "totals": {
            "raw": 0,
            "short_reader": 0,
            "long_or_generative": 0,
            "invalid_or_filtered": 0,
            "ambiguous": 0,
        },
    }

    for split in ("train", "dev", "test"):
        examples = _load_split(source_dir / f"{split}.json")
        kept: list[dict[str, Any]] = []
        long_or_generative: list[dict[str, Any]] = []
        reason_counts: dict[str, int] = {}
        qtype_counts: dict[str, int] = {}
        ambiguous_count = 0

        for example in examples:
            reason, meta = _classify_keep(
                example,
                min_answer_len=min_answer_len,
                max_answer_len=max_answer_len,
                filter_ambiguous=filter_ambiguous,
            )
            qtype_counts[meta["question_type"]] = qtype_counts.get(meta["question_type"], 0) + 1
            if int(meta["occurrence_count"]) > 1:
                ambiguous_count += 1
            enriched = {**example, "reader_short_meta": meta, "filter_reason": reason}
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
            if reason == "short_reader":
                kept.append(enriched)
            elif reason == "long_or_generative":
                long_or_generative.append(enriched)

        write_json(kept, short_dir / f"{split}.json")
        write_json(long_or_generative, long_dir / f"{split}.json")
        invalid_or_filtered = len(examples) - len(kept) - len(long_or_generative)
        stats["splits"][split] = {
            "raw": len(examples),
            "short_reader": len(kept),
            "long_or_generative": len(long_or_generative),
            "invalid_or_filtered": invalid_or_filtered,
            "ambiguous": ambiguous_count,
            "reason_counts": reason_counts,
            "question_type_counts": qtype_counts,
        }
        stats["totals"]["raw"] += len(examples)
        stats["totals"]["short_reader"] += len(kept)
        stats["totals"]["long_or_generative"] += len(long_or_generative)
        stats["totals"]["invalid_or_filtered"] += invalid_or_filtered
        stats["totals"]["ambiguous"] += ambiguous_count

    write_json(stats, short_dir / "reader_short_stats.json")
    write_json(stats, long_dir / "reader_long_or_generative_stats.json")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="构建 Reader v2 短答案训练集")
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_SETTINGS.reader_data_dir)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_SETTINGS.project_root / "data" / "reader_short",
    )
    parser.add_argument(
        "--long_output_dir",
        type=Path,
        default=DEFAULT_SETTINGS.project_root / "data" / "reader_long_or_generative",
    )
    parser.add_argument("--min_answer_len", type=int, default=2)
    parser.add_argument("--max_answer_len", type=int, default=80)
    parser.add_argument("--filter_ambiguous", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stats = build_reader_short_data(
        args.data_dir,
        args.output_dir,
        args.long_output_dir,
        args.min_answer_len,
        args.max_answer_len,
        args.filter_ambiguous,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
