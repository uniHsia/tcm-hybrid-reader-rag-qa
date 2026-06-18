"""Tests for the modern TCM seed-pack importer."""

from __future__ import annotations

import json

from scripts.import_modern_seed_pack import import_seed_pack, normalize_records
from src.data_loader import load_documents


def _record(doc_id: str, source_type: str, source_refs: list[str]) -> dict:
    return {
        "id": doc_id,
        "title": "测试条目",
        "content": "这是一条长度足够的现代中医或公共医疗安全测试资料。",
        "source_type": source_type,
        "category": "测试",
        "subcategory": "test",
        "keywords": ["测试"],
        "source": "manual_seed",
        "source_refs": source_refs,
        "safety_note": "仅供测试。",
    }


def test_normalize_records_uses_doc_id_and_public_source():
    records, statistics = normalize_records(
        [_record("modern_tcm_0001", "modern_tcm", ["https://example.com/a"])],
        "modern_tcm",
    )

    assert records[0]["doc_id"] == "modern_tcm_0001"
    assert records[0]["source"] == "https://example.com/a"
    assert records[0]["authority_level"] == "manual_seed_with_reference"
    assert statistics["linked_source_count"] == 1


def test_import_seed_pack_creates_non_overlapping_loadable_files(tmp_path):
    pack_dir = tmp_path / "pack"
    raw_dir = tmp_path / "raw"
    pack_dir.mkdir()
    (pack_dir / "modern_tcm_seed.json").write_text(
        json.dumps([_record("modern_tcm_0001", "modern_tcm", [])], ensure_ascii=False),
        encoding="utf-8",
    )
    (pack_dir / "public_medical_safety_seed.json").write_text(
        json.dumps(
            [
                _record(
                    "public_medical_0001",
                    "public_medical",
                    ["https://example.com/safety"],
                )
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    report = import_seed_pack(pack_dir, raw_dir)
    documents = load_documents(raw_dir)

    assert report["modern_tcm/modern_tcm_seed.json"]["record_count"] == 1
    assert report["public_medical/public_medical_safety_seed.json"]["record_count"] == 1
    assert {document["doc_id"] for document in documents} == {
        "modern_tcm_0001",
        "public_medical_0001",
    }
    assert {document["source_type"] for document in documents} == {
        "modern_tcm",
        "public_medical",
    }
