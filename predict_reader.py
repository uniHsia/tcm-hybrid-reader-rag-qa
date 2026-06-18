"""Run one extractive Reader prediction from the command line."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import DEFAULT_SETTINGS
from src.reader import QAReader


def parse_args() -> argparse.Namespace:
    """Parse prediction arguments."""

    parser = argparse.ArgumentParser(description="Reader 单条抽取式问答预测")
    parser.add_argument("--model_dir", type=Path, default=Path(DEFAULT_SETTINGS.reader_model))
    parser.add_argument("--question", required=True)
    parser.add_argument("--context", required=True)
    return parser.parse_args()


def main() -> int:
    """Run prediction and print JSON."""

    args = parse_args()
    reader = QAReader(str(args.model_dir))
    result = reader.extract_answer(args.question, args.context)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
