"""Validate and import the modern TCM seed pack into data/raw."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACK_DIR = PROJECT_ROOT / "tcm_modern_seed_pack"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"

IMPORT_TARGETS = {
    "modern_tcm_seed.json": (
        "modern_tcm",
        Path("modern_tcm") / "modern_tcm_seed.json",
    ),
    "public_medical_safety_seed.json": (
        "public_medical",
        Path("public_medical") / "public_medical_safety_seed.json",
    ),
}


def _read_records(path: Path) -> list[dict[str, Any]]:
    """Read a JSON list and reject unsupported top-level structures."""

    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list) or not all(
        isinstance(item, dict) for item in payload
    ):
        raise ValueError(f"{path.name} must contain a JSON object list")
    return payload


def _valid_url(value: str) -> bool:
    """Return whether a value is an HTTP(S) URL."""

    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def normalize_records(
    records: list[dict[str, Any]], expected_source_type: str
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Normalize records to the project schema and return quality statistics."""

    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    missing_source_refs = 0

    for index, record in enumerate(records, start=1):
        doc_id = str(record.get("doc_id") or record.get("id") or "").strip()
        title = str(record.get("title") or "").strip()
        content = str(record.get("content") or "").strip()
        source_type = str(record.get("source_type") or "").strip()
        if not doc_id or not title or not content:
            raise ValueError(f"record {index} is missing doc_id/id, title, or content")
        if doc_id in seen_ids:
            raise ValueError(f"duplicate doc_id: {doc_id}")
        if source_type != expected_source_type:
            raise ValueError(
                f"{doc_id} source_type must be {expected_source_type}, got {source_type}"
            )
        seen_ids.add(doc_id)

        raw_refs = record.get("source_refs") or []
        if not isinstance(raw_refs, list):
            raise ValueError(f"{doc_id} source_refs must be a list")
        source_refs = [
            str(value).strip()
            for value in raw_refs
            if str(value).strip() and _valid_url(str(value).strip())
        ]
        if len(source_refs) != len([value for value in raw_refs if str(value).strip()]):
            raise ValueError(f"{doc_id} contains an invalid source reference URL")

        original_source = str(record.get("source") or "").strip()
        source = source_refs[0] if source_refs else original_source
        if not source_refs:
            missing_source_refs += 1

        normalized.append(
            {
                "doc_id": doc_id,
                "title": title,
                "content": content,
                "source": source,
                "source_type": source_type,
                "category": str(record.get("category") or "").strip(),
                "subcategory": str(record.get("subcategory") or "").strip(),
                "keywords": [
                    str(value).strip()
                    for value in (record.get("keywords") or [])
                    if str(value).strip()
                ],
                "source_refs": source_refs,
                "safety_note": str(record.get("safety_note") or "").strip(),
                "original_source": original_source,
                "authority_level": (
                    "manual_seed_with_reference"
                    if source_refs
                    else "manual_seed_unverified"
                ),
                "source_link_status": "linked" if source_refs else "missing",
                "review_status": "needs_expert_review",
            }
        )

    return normalized, {
        "record_count": len(normalized),
        "linked_source_count": len(normalized) - missing_source_refs,
        "missing_source_count": missing_source_refs,
    }


def import_seed_pack(pack_dir: Path, raw_dir: Path) -> dict[str, dict[str, int]]:
    """Import the two non-overlapping seed files into their raw-data folders."""

    report: dict[str, dict[str, int]] = {}
    for filename, (source_type, relative_target) in IMPORT_TARGETS.items():
        source_path = pack_dir / filename
        if not source_path.exists():
            raise FileNotFoundError(f"missing seed file: {source_path}")

        records = _read_records(source_path)
        normalized, statistics = normalize_records(records, source_type)
        target = raw_dir / relative_target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(normalized, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        report[relative_target.as_posix()] = statistics
    return report


def main() -> int:
    """Run the seed-pack importer."""

    parser = argparse.ArgumentParser(
        description="Validate and import modern TCM/public medical seed data"
    )
    parser.add_argument("--pack_dir", type=Path, default=DEFAULT_PACK_DIR)
    parser.add_argument("--raw_dir", type=Path, default=DEFAULT_RAW_DIR)
    args = parser.parse_args()

    report = import_seed_pack(args.pack_dir, args.raw_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
