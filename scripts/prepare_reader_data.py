"""Prepare Reader train/dev/test data from qa_samples.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_SETTINGS
from src.reader_dataset import prepare_reader_data


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="构造抽取式 Reader 微调数据")
    parser.add_argument(
        "--qa_samples_path", type=Path, default=DEFAULT_SETTINGS.qa_samples_path
    )
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_SETTINGS.reader_data_dir)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    """Run Reader data preparation."""

    args = parse_args()
    stats = prepare_reader_data(
        qa_samples_path=args.qa_samples_path,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
