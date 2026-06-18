"""Split long documents using paragraph and sentence boundaries."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .logger import LOGGER
from .utils import ensure_positive_int, write_json


BOUNDARIES = frozenset("\n。！？；")


def _choose_boundary(text: str, start: int, maximum_end: int, minimum_end: int) -> int:
    for index in range(maximum_end - 1, minimum_end - 1, -1):
        if text[index] in BOUNDARIES:
            return index + 1
    return maximum_end


def split_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """Split text into bounded overlapping chunks, preferring semantic boundaries."""

    ensure_positive_int(chunk_size, "chunk_size")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap 不能小于 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        maximum_end = min(start + chunk_size, length)
        if maximum_end == length:
            end = length
        else:
            minimum_end = min(maximum_end, start + max(chunk_size // 2, 1))
            end = _choose_boundary(text, start, maximum_end, minimum_end)

        content = text[start:end].strip()
        if content:
            chunks.append(content)
        if end >= length:
            break

        next_start = max(0, end - chunk_overlap)
        if next_start <= start:
            next_start = end
        start = next_start
    return chunks


def split_documents(
    documents: Iterable[dict[str, str]],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    output_path: Path | str | None = None,
) -> list[dict[str, str]]:
    """Split standardized documents and optionally save chunk metadata."""

    chunks: list[dict[str, str]] = []
    for document in documents:
        try:
            pieces = split_text(
                str(document.get("content", "")),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for number, content in enumerate(pieces, start=1):
                doc_id = str(document.get("doc_id", "")).strip()
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "chunk_id": f"{doc_id}_chunk_{number:04d}",
                        "title": str(document.get("title", "")).strip(),
                        "content": content,
                        "source": str(document.get("source", "")).strip(),
                        "source_type": str(
                            document.get("source_type", "modern_tcm")
                        ).strip(),
                    }
                )
        except (TypeError, ValueError) as exc:
            LOGGER.exception("文档切块失败，已跳过 %s: %s", document.get("doc_id"), exc)

    if output_path is not None:
        write_json(chunks, output_path)
        LOGGER.info("已保存 %d 个文献片段至 %s", len(chunks), output_path)
    return chunks
