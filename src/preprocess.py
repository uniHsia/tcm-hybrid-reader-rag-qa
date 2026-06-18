"""Text cleaning and document standardization."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from .logger import LOGGER
from .utils import write_json


PUNCTUATION_TRANSLATION = str.maketrans(
    {
        ",": "，",
        ";": "；",
        ":": "：",
        "!": "！",
        "?": "？",
        "(": "（",
        ")": "）",
    }
)
PAGE_NUMBER_PATTERN = re.compile(
    r"^\s*(?:第\s*)?\d+\s*(?:页|/\s*\d+\s*页?)?\s*$|^\s*[-—–]\s*\d+\s*[-—–]\s*$"
)


def clean_text(text: str) -> str:
    """Clean layout noise while preserving domain terminology and paragraph order."""

    if not isinstance(text, str):
        text = str(text)
    text = (
        text.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\t", " ")
    )
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", " ")
    text = text.strip()
    if text.startswith('"'):
        text = text[1:].lstrip()
    if text.endswith('"'):
        text = text[:-1].rstrip()
    text = text.translate(PUNCTUATION_TRANSLATION)

    paragraphs: list[str] = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t\f\v]+", " ", line).strip()
        if not line or PAGE_NUMBER_PATTERN.fullmatch(line):
            continue
        line = re.sub(r"([，。；：！？、])\1+", r"\1", line)
        paragraphs.append(line)
    return "\n".join(paragraphs)


def preprocess_documents(
    documents: Iterable[dict[str, str]], output_path: Path | str
) -> list[dict[str, str]]:
    """Clean documents, skip empty results, and save standardized JSON."""

    processed: list[dict[str, str]] = []
    for document in documents:
        try:
            cleaned = clean_text(document.get("content", ""))
            if not cleaned:
                LOGGER.warning("文档清洗后为空，已跳过: %s", document.get("doc_id", "未知"))
                continue
            processed.append(
                {
                    "doc_id": str(document.get("doc_id", "")).strip(),
                    "title": str(document.get("title", "")).strip(),
                    "content": cleaned,
                    "source": str(document.get("source", "")).strip(),
                    "source_type": str(document.get("source_type", "modern_tcm")).strip(),
                }
            )
        except Exception as exc:
            LOGGER.exception("文档清洗失败，已跳过 %s: %s", document.get("doc_id"), exc)

    write_json(processed, output_path)
    LOGGER.info("已保存 %d 篇清洗文档至 %s", len(processed), output_path)
    return processed
