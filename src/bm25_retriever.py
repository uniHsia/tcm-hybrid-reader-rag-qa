"""Persistent BM25 retrieval for exact terminology and classical-text matching."""

from __future__ import annotations

import heapq
import math
import pickle
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .logger import LOGGER
from .source_router import VALID_SOURCE_TYPES, allowed_source_types, ensure_source_type
from .utils import QUERY_ALIASES, normalize_for_match


BM25_SCHEMA_VERSION = 1


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize Chinese text with Jieba search-mode terms."""

    import jieba

    normalized = normalize_for_match(text)
    for source, target in QUERY_ALIASES:
        normalized = normalized.replace(source, target)
    if not normalized:
        return []
    words = [
        token.strip()
        for token in jieba.lcut_for_search(normalized)
        if len(token.strip()) >= 2
    ]
    return words or [normalized]


def build_bm25_index(
    metadata: Iterable[dict[str, Any]],
    output_path: Path | str,
) -> dict[str, Any]:
    """Build and persist a compact BM25 inverted index aligned with metadata."""

    items = [ensure_source_type(dict(item)) for item in metadata]
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    document_lengths: list[int] = []
    for index, item in enumerate(items):
        tokens = tokenize_for_bm25(f"{item.get('title', '')} {item.get('content', '')}")
        frequencies = Counter(tokens)
        document_lengths.append(sum(frequencies.values()))
        for token, frequency in frequencies.items():
            postings[token].append((index, frequency))

    payload = {
        "schema_version": BM25_SCHEMA_VERSION,
        "document_count": len(items),
        "average_document_length": (
            sum(document_lengths) / len(document_lengths) if document_lengths else 0.0
        ),
        "document_lengths": document_lengths,
        "postings": dict(postings),
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as file:
        pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)
    LOGGER.info("BM25 索引构建完成：%d 个片段，目录 %s", len(items), target)
    return {
        "document_count": len(items),
        "term_count": len(postings),
        "path": str(target),
    }


class BM25Retriever:
    """BM25 retriever sharing the same metadata order as the FAISS index."""

    def __init__(
        self,
        metadata: list[dict[str, Any]],
        index_path: Path | str | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.metadata = metadata
        for index, item in enumerate(self.metadata):
            if str(item.get("source_type", "")) not in VALID_SOURCE_TYPES:
                self.metadata[index] = ensure_source_type(item)
        self.index_path = Path(index_path) if index_path else None
        self.k1 = float(k1)
        self.b = float(b)
        self._index = self._load_or_build()

    def _load_or_build(self) -> dict[str, Any]:
        if self.index_path and self.index_path.exists():
            try:
                with self.index_path.open("rb") as file:
                    payload = pickle.load(file)
                if (
                    payload.get("schema_version") == BM25_SCHEMA_VERSION
                    and payload.get("document_count") == len(self.metadata)
                ):
                    return payload
                LOGGER.warning("BM25 索引与当前 metadata 不一致，将自动重建")
            except (OSError, pickle.PickleError, EOFError, AttributeError) as exc:
                LOGGER.warning("BM25 索引加载失败，将自动重建: %s", exc)

        if self.index_path is None:
            import tempfile

            temporary = Path(tempfile.gettempdir()) / "tcm_bm25_temporary.pkl"
            build_bm25_index(self.metadata, temporary)
            with temporary.open("rb") as file:
                return pickle.load(file)

        build_bm25_index(self.metadata, self.index_path)
        with self.index_path.open("rb") as file:
            return pickle.load(file)

    def search(
        self,
        query: str,
        top_k: int = 30,
        search_scope: str = "all",
    ) -> list[dict[str, Any]]:
        """Return top BM25 candidates inside the selected source scope."""

        tokens = tokenize_for_bm25(query)
        if not tokens or top_k <= 0:
            return []
        allowed = allowed_source_types(search_scope)
        scores: dict[int, float] = defaultdict(float)
        document_count = int(self._index["document_count"])
        average_length = float(self._index["average_document_length"]) or 1.0
        lengths = self._index["document_lengths"]
        postings = self._index["postings"]

        for token in tokens:
            token_postings = postings.get(token, ())
            document_frequency = len(token_postings)
            if not document_frequency:
                continue
            idf = math.log(1.0 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5))
            for index, frequency in token_postings:
                if self.metadata[index]["source_type"] not in allowed:
                    continue
                length_ratio = lengths[index] / average_length
                denominator = frequency + self.k1 * (1.0 - self.b + self.b * length_ratio)
                scores[index] += idf * frequency * (self.k1 + 1.0) / denominator

        ranked = heapq.nlargest(top_k, scores.items(), key=lambda item: item[1])
        results: list[dict[str, Any]] = []
        for index, score in ranked:
            item = dict(self.metadata[index])
            item.update(
                {
                    "bm25_score": float(score),
                    "vector_score": None,
                    "score": 0.0,
                }
            )
            results.append(item)
        return results
