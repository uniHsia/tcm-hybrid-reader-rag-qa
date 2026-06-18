"""Load heterogeneous raw text files into a unified document schema."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

from .logger import LOGGER
from .source_router import infer_source_type
from .utils import stable_id


SUPPORTED_SUFFIXES = {".txt", ".csv", ".json", ".jsonl"}
IGNORED_FILENAMES = {"import_manifest.json"}
CONTENT_KEYS = ("content", "text", "body", "document", "article", "内容", "正文", "文本")
TITLE_KEYS = ("title", "name", "subject", "标题", "题名", "名称")
ID_KEYS = ("doc_id", "document_id", "id", "文档编号", "编号")
SOURCE_KEYS = ("source", "url", "file", "来源", "出处")
SOURCE_TYPE_KEYS = ("source_type", "数据源类型", "来源类型")
ANNOTATION_KEYS = ("annotations", "qas", "questions", "问答", "标注")
QUESTION_KEYS = ("question", "q", "query", "问题")
ANSWER_KEYS = ("answer", "a", "答案")


def _first_value(record: dict[str, Any], keys: Iterable[str]) -> Any:
    lowered = {str(key).lower(): value for key, value in record.items()}
    for key in keys:
        value = lowered.get(key.lower())
        if value is not None and str(value).strip():
            return value
    return None


def _read_text(path: Path) -> str:
    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"无法识别文件编码: {last_error}")


def _records_from_json(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        return []

    for key in ("documents", "data", "records", "items", "文档", "数据"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]

    if _first_value(payload, CONTENT_KEYS) is not None:
        return [payload]

    if payload and all(isinstance(value, str) for value in payload.values()):
        return [{"title": key, "content": value} for key, value in payload.items()]
    return []


def _load_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [{"title": path.stem, "content": _read_text(path)}]
    if suffix == ".csv":
        text = _read_text(path)
        return [dict(row) for row in csv.DictReader(text.splitlines())]
    if suffix == ".json":
        return _records_from_json(json.loads(_read_text(path)))
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        for line_number, line in enumerate(_read_text(path).splitlines(), start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if isinstance(item, dict):
                    records.append(item)
                else:
                    LOGGER.warning("%s 第 %d 行不是 JSON 对象，已跳过", path, line_number)
            except json.JSONDecodeError as exc:
                LOGGER.warning("%s 第 %d 行解析失败，已跳过: %s", path, line_number, exc)
        return records
    return []


def _normalize_record(
    record: dict[str, Any], path: Path, row_number: int, raw_dir: Path
) -> dict[str, str] | None:
    content = _first_value(record, CONTENT_KEYS)
    if content is None or not str(content).strip():
        LOGGER.warning("%s 第 %d 条记录缺少正文，已跳过", path, row_number)
        return None

    try:
        relative_source = path.resolve().relative_to(raw_dir.resolve()).as_posix()
    except ValueError:
        relative_source = path.name

    source = _first_value(record, SOURCE_KEYS) or relative_source
    title = _first_value(record, TITLE_KEYS) or path.stem
    doc_id = _first_value(record, ID_KEYS) or stable_id(
        "doc", f"{relative_source}:{row_number}:{title}"
    )
    source_type = infer_source_type(
        source=str(source),
        doc_id=str(doc_id),
        title=str(title),
        explicit=str(_first_value(record, SOURCE_TYPE_KEYS) or ""),
        raw_path=relative_source,
    )
    return {
        "doc_id": str(doc_id).strip(),
        "title": str(title).strip(),
        "content": str(content).strip(),
        "source": str(source).strip(),
        "source_type": source_type,
    }


def load_documents(raw_dir: Path | str) -> list[dict[str, str]]:
    """Recursively load supported files and return unified document dictionaries."""

    root = Path(raw_dir)
    if not root.exists():
        LOGGER.error("原始数据目录不存在: %s", root)
        return []
    if not root.is_dir():
        LOGGER.error("原始数据路径不是目录: %s", root)
        return []

    documents: list[dict[str, str]] = []
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_SUFFIXES
        and path.name not in IGNORED_FILENAMES
    )
    if not files:
        LOGGER.warning("目录中未找到 txt/csv/json/jsonl 文件: %s", root)
        return []

    for path in files:
        try:
            records = _load_records(path)
            if not records:
                LOGGER.warning("文件中未识别到有效记录: %s", path)
                continue
            for row_number, record in enumerate(records, start=1):
                document = _normalize_record(record, path, row_number, root)
                if document:
                    documents.append(document)
        except (OSError, ValueError, csv.Error, json.JSONDecodeError) as exc:
            LOGGER.exception("读取文件失败，已跳过 %s: %s", path, exc)

    LOGGER.info("完成原始数据读取：%d 个文件，%d 篇有效文档", len(files), len(documents))
    return documents


def load_qa_samples(
    raw_dir: Path | str, output_path: Path | str | None = None
) -> list[dict[str, Any]]:
    """Extract embedded QA annotations from raw JSON/JSONL records.

    Each exported sample keeps the source document id and context so it can be
    used for retrieval evaluation, answer evaluation, or future reader
    fine-tuning.
    """

    root = Path(raw_dir)
    if not root.exists() or not root.is_dir():
        LOGGER.warning("无法导出 QA 标注，原始数据目录无效: %s", root)
        return []

    samples: list[dict[str, Any]] = []
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".json", ".jsonl"}
        and path.name not in IGNORED_FILENAMES
    )
    for path in files:
        try:
            records = _load_records(path)
            try:
                relative_source = path.resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                relative_source = path.name

            for row_number, record in enumerate(records, start=1):
                annotations = _first_value(record, ANNOTATION_KEYS)
                if not isinstance(annotations, list):
                    continue
                content = str(_first_value(record, CONTENT_KEYS) or "").strip()
                record_id = _first_value(record, ID_KEYS)
                doc_id = str(
                    record_id
                    or stable_id("doc", f"{relative_source}:{row_number}:{path.stem}")
                ).strip()
                source = str(_first_value(record, SOURCE_KEYS) or relative_source).strip()
                for annotation_number, annotation in enumerate(annotations, start=1):
                    if not isinstance(annotation, dict):
                        continue
                    question = str(_first_value(annotation, QUESTION_KEYS) or "").strip()
                    answer = str(_first_value(annotation, ANSWER_KEYS) or "").strip()
                    if not question or not answer:
                        LOGGER.warning(
                            "%s 文档 %s 的第 %d 条 QA 标注不完整，已跳过",
                            path,
                            doc_id,
                            annotation_number,
                        )
                        continue
                    samples.append(
                        {
                            "sample_id": f"{doc_id}_qa_{annotation_number:04d}",
                            "question": question,
                            "answer": answer,
                            "relevant_doc_id": doc_id,
                            "relevant_source": source,
                            "context": content,
                            "answer_in_context": answer in content,
                        }
                    )
        except (OSError, ValueError, csv.Error, json.JSONDecodeError) as exc:
            LOGGER.exception("QA 标注导出失败，已跳过 %s: %s", path, exc)

    if output_path is not None:
        from .utils import write_json

        write_json(samples, output_path)
        LOGGER.info("已导出 %d 条 QA 标注至 %s", len(samples), output_path)
    return samples
