"""Download and normalize the classical-tcm-canon dataset for this project."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


REPO_ID = "wangekxy/classical-tcm-canon"
DATASET_URL = f"https://huggingface.co/datasets/{REPO_ID}"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="导入 classical-tcm-canon 中医古籍数据集")
    parser.add_argument("--repo_id", default=REPO_ID)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=project_root / "data" / "raw" / "classical_tcm_canon",
    )
    parser.add_argument(
        "--ship_tier",
        choices=("all", "A", "B"),
        default="all",
        help="all=全部；A=多源验证作品；B=单源清洁文本",
    )
    return parser.parse_args()


def _display_title(record: dict[str, Any]) -> str:
    parts = [
        str(record.get("work_family") or "").strip(),
        str(record.get("title") or "").strip(),
    ]
    author = str(record.get("author") or "").strip()
    dynasty = str(record.get("dynasty") or "").strip()
    if dynasty or author:
        parts.append("·".join(part for part in (dynasty, author) if part))
    return "｜".join(dict.fromkeys(part for part in parts if part))


def normalize_record(record: dict[str, Any], dataset_url: str) -> dict[str, Any]:
    """Convert one dataset row into the project's raw document schema."""

    record_id = str(record["id"]).strip()
    return {
        "doc_id": record_id,
        "title": _display_title(record),
        "content": str(record["text"]).strip(),
        "source": f"{dataset_url}#record={record_id}",
        "metadata": {
            "dataset": REPO_ID,
            "work_family": record.get("work_family"),
            "original_title": record.get("title"),
            "author": record.get("author"),
            "dynasty": record.get("dynasty"),
            "rights_status": record.get("rights_status"),
            "rights_basis": record.get("rights_basis"),
            "validation_status": record.get("validation_status"),
            "ship_tier": record.get("ship_tier"),
            "char_count": record.get("char_count"),
        },
    }


def main() -> int:
    """Download the Parquet source and write normalized project JSON."""

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = hf_hub_download(
        args.repo_id, "classical-tcm-canon.parquet", repo_type="dataset"
    )
    readme_path = hf_hub_download(args.repo_id, "README.md", repo_type="dataset")

    rows = pq.read_table(parquet_path).to_pylist()
    if args.ship_tier != "all":
        rows = [row for row in rows if row.get("ship_tier") == args.ship_tier]
    documents = [normalize_record(row, DATASET_URL) for row in rows]

    output_path = args.output_dir / "classical_tcm_canon.json"
    output_path.write_text(
        json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    source_readme = args.output_dir / "SOURCE_README.md"
    source_readme.write_text(Path(readme_path).read_text(encoding="utf-8"), encoding="utf-8")

    manifest = {
        "repo_id": args.repo_id,
        "dataset_url": DATASET_URL,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "ship_tier_filter": args.ship_tier,
        "document_count": len(documents),
        "character_count": sum(len(document["content"]) for document in documents),
        "work_families": dict(Counter(row["work_family"] for row in rows)),
        "source_revision": Path(parquet_path).parent.name,
        "license_note": (
            "Repository metadata declares license=other/proprietary-commercial, "
            "while its README states the underlying texts are public-domain. "
            "Keep attribution and verify usage requirements before redistribution."
        ),
    }
    (args.output_dir / "import_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"导入完成：{len(documents)} 部古籍，"
        f"{manifest['character_count']:,} 字符，输出 {output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
