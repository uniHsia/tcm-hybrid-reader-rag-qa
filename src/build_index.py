"""Build and persist a FAISS cosine-similarity index."""

from __future__ import annotations

import shutil
import tempfile
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .logger import LOGGER
from .config import DEFAULT_SETTINGS
from .runtime import resolve_torch_device
from .source_router import ensure_source_type
from .utils import write_json


def _requires_faiss_path_bridge(path: Path) -> bool:
    """Return whether FAISS should use an ASCII temporary path on Windows."""

    return not str(path.resolve()).isascii()


def write_faiss_index(index: Any, path: Path | str) -> None:
    """Write a FAISS index, handling Windows paths that contain Unicode."""

    import faiss

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not _requires_faiss_path_bridge(target):
        faiss.write_index(index, str(target))
        return

    with tempfile.TemporaryDirectory(prefix="tcm_faiss_") as directory:
        temporary = Path(directory) / "index.faiss"
        faiss.write_index(index, str(temporary))
        shutil.copy2(temporary, target)
    LOGGER.debug("已通过临时路径写入 FAISS 索引: %s", target)


def read_faiss_index(path: Path | str) -> Any:
    """Read a FAISS index, handling Windows paths that contain Unicode."""

    import faiss

    source = Path(path)
    if not _requires_faiss_path_bridge(source):
        return faiss.read_index(str(source))

    with tempfile.TemporaryDirectory(prefix="tcm_faiss_") as directory:
        temporary = Path(directory) / "index.faiss"
        shutil.copy2(source, temporary)
        index = faiss.read_index(str(temporary))
    LOGGER.debug("已通过临时路径读取 FAISS 索引: %s", source)
    return index


def load_embedding_model(model_name_or_path: str) -> Any:
    """Load a Sentence-Transformers model with an actionable error message."""

    try:
        from sentence_transformers import SentenceTransformer

        allow_download = os.getenv("TCM_EMBEDDING_ALLOW_DOWNLOAD", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        device = resolve_torch_device(DEFAULT_SETTINGS.runtime_device)
        model = SentenceTransformer(
            model_name_or_path,
            device=device,
            local_files_only=not allow_download,
        )
        LOGGER.info("Embedding 模型加载完成：%s (%s)", model_name_or_path, device)
        return model
    except Exception as exc:
        raise RuntimeError(
            f"Embedding 模型加载失败: {model_name_or_path}。"
            "请检查本地缓存/模型路径；首次联网下载时设置 "
            "TCM_EMBEDDING_ALLOW_DOWNLOAD=1。"
        ) from exc


def encode_texts(model: Any, texts: list[str]) -> np.ndarray:
    """Encode and L2-normalize texts for cosine similarity via inner product."""

    try:
        vectors = model.encode(
            texts,
            batch_size=DEFAULT_SETTINGS.embedding_batch_size,
            show_progress_bar=len(texts) > 32,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
    except Exception as exc:
        raise RuntimeError(f"文本向量化失败: {exc}") from exc
    return np.asarray(vectors, dtype=np.float32)


def build_faiss_index(
    chunks: Iterable[dict[str, str]],
    index_dir: Path | str,
    embedding_model: str,
    build_parameters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Encode chunks, rebuild a FAISS index, and persist metadata and config."""

    items = [
        ensure_source_type(dict(chunk))
        for chunk in chunks
        if str(chunk.get("content", "")).strip()
    ]
    if not items:
        raise ValueError("没有可用于构建索引的文献片段")

    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "未安装 FAISS。请运行 pip install faiss-cpu，"
            "或使用 conda install -c conda-forge faiss-cpu。"
        ) from exc

    LOGGER.info("正在加载 Embedding 模型: %s", embedding_model)
    model = load_embedding_model(embedding_model)
    vectors = encode_texts(model, [item["content"] for item in items])
    if vectors.ndim != 2 or vectors.shape[0] != len(items):
        raise RuntimeError("Embedding 输出维度异常，无法构建索引")

    index = faiss.IndexFlatIP(int(vectors.shape[1]))
    index.add(vectors)

    target = Path(index_dir)
    target.mkdir(parents=True, exist_ok=True)
    write_faiss_index(index, target / "index.faiss")
    write_json(items, target / "metadata.json")
    config = {
        "embedding_model": embedding_model,
        "dimension": int(vectors.shape[1]),
        "document_count": len(items),
        "metric": "cosine_similarity",
        "normalize_embeddings": True,
        "build_parameters": build_parameters or {},
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    write_json(config, target / "index_config.json")
    LOGGER.info("FAISS 索引构建完成：%d 个片段，目录 %s", len(items), target)
    return config
