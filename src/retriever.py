"""Hybrid FAISS + BM25 retrieval with source routing and optional reranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .bm25_retriever import BM25Retriever
from .build_index import encode_texts, load_embedding_model, read_faiss_index
from .config import DEFAULT_SETTINGS
from .logger import LOGGER
from .reranker import BGEReranker
from .source_router import (
    allowed_source_types,
    ensure_source_type,
    normalize_search_scope,
    routing_bonus,
)
from .utils import lexical_overlap_score, normalize_for_match, read_json


class FAISSRetriever:
    """Cosine-similarity retriever backed by the persisted FAISS index."""

    def __init__(
        self,
        index_dir: Path | str,
        embedding_model: str | None = None,
        candidate_multiplier: int = DEFAULT_SETTINGS.retrieval_candidate_multiplier,
    ) -> None:
        self.index_dir = Path(index_dir)
        required = [
            self.index_dir / "index.faiss",
            self.index_dir / "metadata.json",
            self.index_dir / "index_config.json",
        ]
        missing = [path.name for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"索引文件缺失: {', '.join(missing)}。请先运行 python run_build_index.py。"
            )
        try:
            import faiss  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("未安装 FAISS，无法加载向量索引") from exc

        self.config: dict[str, Any] = read_json(self.index_dir / "index_config.json")
        self.metadata = [
            ensure_source_type(item)
            for item in read_json(self.index_dir / "metadata.json")
        ]
        configured_model = str(self.config.get("embedding_model", "")).strip()
        selected_model = embedding_model or configured_model
        if embedding_model and configured_model and embedding_model != configured_model:
            raise ValueError(
                "查询使用的 Embedding 模型与索引配置不一致："
                f"{embedding_model} != {configured_model}"
            )
        if not selected_model:
            raise ValueError("索引配置中缺少 embedding_model")

        self.index = read_faiss_index(self.index_dir / "index.faiss")
        if self.index.ntotal != len(self.metadata):
            raise RuntimeError("FAISS 向量数量与 metadata 数量不一致，请重新构建索引")
        self.embedding_model_name = selected_model
        self.embedding_model = load_embedding_model(selected_model)
        self.candidate_multiplier = max(1, int(candidate_multiplier))

    def search(
        self,
        query: str,
        top_k: int = 30,
        score_threshold: float | None = 0.3,
        search_scope: str = "all",
    ) -> list[dict[str, Any]]:
        """Return vector candidates inside the selected source scope."""

        query = str(query).strip()
        if not query or top_k <= 0 or self.index.ntotal == 0:
            return []
        allowed = allowed_source_types(search_scope)
        scope = normalize_search_scope(search_scope)
        # FAISS IndexFlatIP has no metadata filter. Search the complete flat index
        # for scoped requests so filtering cannot hide valid in-scope results.
        limit = (
            int(self.index.ntotal)
            if scope != "all"
            else min(max(top_k * self.candidate_multiplier, 200), int(self.index.ntotal))
        )
        vector = encode_texts(self.embedding_model, [query])
        scores, indices = self.index.search(vector, limit)
        results: list[dict[str, Any]] = []
        for score, index_id in zip(scores[0], indices[0]):
            if index_id < 0:
                continue
            numeric_score = float(score)
            if score_threshold is not None and numeric_score < score_threshold:
                continue
            metadata = dict(self.metadata[int(index_id)])
            if metadata["source_type"] not in allowed:
                continue
            metadata.update(
                {
                    "vector_score": numeric_score,
                    "bm25_score": None,
                    "score": numeric_score,
                }
            )
            results.append(metadata)
            if len(results) >= top_k:
                break
        return results


class Retriever:
    """Hybrid retriever: FAISS + BM25 recall, fusion, routing, and reranking."""

    def __init__(
        self,
        index_dir: Path | str,
        embedding_model: str | None = None,
        enable_reranker: bool | None = None,
        vector_retriever: FAISSRetriever | None = None,
        bm25_retriever: BM25Retriever | None = None,
        reranker: BGEReranker | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.vector_retriever = vector_retriever or FAISSRetriever(
            self.index_dir, embedding_model=embedding_model
        )
        self.metadata = self.vector_retriever.metadata
        self.bm25_retriever = bm25_retriever or BM25Retriever(
            self.metadata, self.index_dir / "bm25_index.pkl"
        )
        reranker_enabled = (
            DEFAULT_SETTINGS.reranker_enabled
            if enable_reranker is None
            else bool(enable_reranker)
        )
        self.reranker = reranker or BGEReranker(
            DEFAULT_SETTINGS.reranker_model,
            enabled=reranker_enabled,
            allow_download=DEFAULT_SETTINGS.reranker_allow_download,
            batch_size=DEFAULT_SETTINGS.reranker_batch_size,
            device=DEFAULT_SETTINGS.runtime_device,
        )
        self.max_chunks_per_doc = DEFAULT_SETTINGS.max_chunks_per_doc
        LOGGER.info("混合检索器加载完成：%d 个片段", len(self.metadata))

    @staticmethod
    def _merge_candidates(
        query: str,
        vector_results: list[dict[str, Any]],
        bm25_results: list[dict[str, Any]],
        search_scope: str,
    ) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        vector_ranks: dict[str, int] = {}
        bm25_ranks: dict[str, int] = {}
        for rank, item in enumerate(vector_results, start=1):
            chunk_id = str(item.get("chunk_id", ""))
            merged[chunk_id] = dict(item)
            vector_ranks[chunk_id] = rank
        for rank, item in enumerate(bm25_results, start=1):
            chunk_id = str(item.get("chunk_id", ""))
            if chunk_id in merged:
                merged[chunk_id]["bm25_score"] = item.get("bm25_score")
            else:
                merged[chunk_id] = dict(item)
            bm25_ranks[chunk_id] = rank

        max_bm25 = max(
            (float(item.get("bm25_score") or 0.0) for item in merged.values()),
            default=0.0,
        )
        candidates: list[dict[str, Any]] = []
        for chunk_id, item in merged.items():
            vector_score = item.get("vector_score")
            vector_normalized = (
                max(0.0, min(1.0, (float(vector_score) + 1.0) / 2.0))
                if vector_score is not None
                else 0.0
            )
            bm25_score = float(item.get("bm25_score") or 0.0)
            bm25_normalized = bm25_score / max_bm25 if max_bm25 > 0 else 0.0
            reciprocal_rank = 0.0
            if chunk_id in vector_ranks:
                reciprocal_rank += 1.0 / (60.0 + vector_ranks[chunk_id])
            if chunk_id in bm25_ranks:
                reciprocal_rank += 1.0 / (60.0 + bm25_ranks[chunk_id])
            reciprocal_rank /= 2.0 / 61.0
            lexical_score = lexical_overlap_score(
                query, f"{item.get('title', '')} {item.get('content', '')}"
            )
            route_bonus = routing_bonus(
                str(item.get("source_type", "")), query, search_scope
            )
            fallback_score = (
                vector_normalized * 0.42
                + bm25_normalized * 0.32
                + reciprocal_rank * 0.16
                + lexical_score * 0.10
                + route_bonus
            )
            item.update(
                {
                    "vector_score": vector_score,
                    "bm25_score": bm25_score if item.get("bm25_score") is not None else None,
                    "score": float(vector_score or 0.0),
                    "lexical_score": lexical_score,
                    "fusion_score": reciprocal_rank,
                    "routing_bonus": route_bonus,
                    "fallback_score": fallback_score,
                }
            )
            candidates.append(item)
        return candidates

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float | None = 0.3,
        search_scope: str = "all",
        use_reranker: bool = True,
    ) -> list[dict[str, Any]]:
        """Run dual recall, merge candidates, route sources, and return final Top-k."""

        query = str(query).strip()
        if not query:
            LOGGER.warning("收到空查询，返回空结果")
            return []
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")

        vector_results = self.vector_retriever.search(
            query,
            top_k=DEFAULT_SETTINGS.vector_recall_k,
            score_threshold=score_threshold,
            search_scope=search_scope,
        )
        bm25_results = self.bm25_retriever.search(
            query,
            top_k=DEFAULT_SETTINGS.bm25_recall_k,
            search_scope=search_scope,
        )
        candidates = self._merge_candidates(
            query, vector_results, bm25_results, search_scope
        )
        if not candidates:
            LOGGER.info("混合检索未命中文献片段: %s", query)
            return []
        candidates.sort(
            key=lambda item: float(item.get("fallback_score", 0.0)),
            reverse=True,
        )
        candidates = candidates[: DEFAULT_SETTINGS.reranker_candidate_k]

        if use_reranker:
            ranked = self.reranker.rerank(query, candidates, len(candidates), search_scope)
        else:
            ranked = []
            for candidate in candidates:
                item = dict(candidate)
                item["reranker_used"] = False
                item["rerank_score"] = float(item.get("fallback_score", 0.0))
                ranked.append(item)
            ranked.sort(key=lambda item: item["rerank_score"], reverse=True)

        results: list[dict[str, Any]] = []
        seen_contents: set[str] = set()
        doc_counts: dict[str, int] = {}
        for candidate in ranked:
            content_key = normalize_for_match(str(candidate.get("content", "")))
            doc_id = str(candidate.get("doc_id", ""))
            if content_key in seen_contents:
                continue
            if doc_counts.get(doc_id, 0) >= self.max_chunks_per_doc:
                continue
            results.append(candidate)
            seen_contents.add(content_key)
            doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
            if len(results) >= top_k:
                break
        return results
