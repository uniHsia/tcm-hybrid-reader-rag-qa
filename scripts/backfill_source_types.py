"""Backfill source_type into existing processed documents, chunks, and metadata."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_SETTINGS
from src.logger import LOGGER
from src.source_router import ensure_source_type
from src.utils import read_json, write_json


def backfill(path: Path) -> int:
    """Add or repair source_type fields without changing item order."""

    if not path.exists():
        LOGGER.warning("文件不存在，跳过 source_type 迁移: %s", path)
        return 0
    payload = read_json(path)
    if not isinstance(payload, list):
        raise ValueError(f"文件不是 JSON 数组: {path}")
    migrated = [ensure_source_type(item) for item in payload]
    write_json(migrated, path)
    LOGGER.info("已迁移 %d 条记录: %s", len(migrated), path)
    return len(migrated)


def main() -> int:
    parser = argparse.ArgumentParser(description="为已有文档、片段和索引元数据补齐 source_type")
    parser.add_argument("--documents", type=Path, default=DEFAULT_SETTINGS.documents_path)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_SETTINGS.chunks_path)
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_SETTINGS.index_dir / "metadata.json",
    )
    args = parser.parse_args()
    total = sum(backfill(path) for path in (args.documents, args.chunks, args.metadata))
    print(f"source_type 迁移完成：共处理 {total} 条记录")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
