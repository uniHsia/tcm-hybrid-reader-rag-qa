"""Central configuration for the TCM RAG QA project."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RERANKER_LOCAL_PATH = (
    PROJECT_ROOT / "models" / "reranker" / "bge-reranker-v2-m3"
)
DEFAULT_READER_CANDIDATES = (
    PROJECT_ROOT / "models" / "qa_reader_macbert_short" / "checkpoint-1622",
    PROJECT_ROOT / "models" / "qa_reader_macbert_short",
    PROJECT_ROOT / "models" / "qa_reader_short",
    PROJECT_ROOT / "models" / "qa_reader",
)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    return int(value) if value is not None else default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    return float(value) if value is not None else default


def _llm_api_key() -> str:
    return os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or ""


def _default_reranker_model() -> str:
    configured = os.getenv("TCM_RERANKER_MODEL")
    if configured:
        return configured
    if (DEFAULT_RERANKER_LOCAL_PATH / "model.safetensors").exists():
        return str(DEFAULT_RERANKER_LOCAL_PATH)
    return "BAAI/bge-reranker-v2-m3"


def _default_reader_model() -> str:
    configured = os.getenv("TCM_READER_MODEL")
    if configured:
        return configured
    for candidate in DEFAULT_READER_CANDIDATES:
        if (candidate / "config.json").exists():
            return str(candidate)
    return str(PROJECT_ROOT / "models" / "qa_reader")


@dataclass(frozen=True)
class Settings:
    """Runtime settings with paths relative to the project root."""

    project_root: Path = PROJECT_ROOT
    raw_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "raw")
    processed_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "processed"
    )
    documents_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "processed" / "documents.json"
    )
    chunks_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "processed" / "chunks.json"
    )
    qa_samples_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "qa_samples"
    )
    qa_samples_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "qa_samples" / "qa_samples.json"
    )
    reader_data_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "reader"
    )
    reader_train_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "reader" / "train.json"
    )
    reader_dev_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "reader" / "dev.json"
    )
    reader_test_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "reader" / "test.json"
    )
    reader_data_stats_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "reader" / "reader_data_stats.json"
    )
    index_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "vector_store" / "faiss_index"
    )
    reader_model: str = field(
        default_factory=_default_reader_model
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "TCM_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5"
        )
    )
    runtime_device: str = field(
        default_factory=lambda: os.getenv("TCM_DEVICE", "auto")
    )
    embedding_batch_size: int = field(
        default_factory=lambda: _env_int("TCM_EMBEDDING_BATCH_SIZE", 64)
    )
    chunk_size: int = 500
    chunk_overlap: int = 100
    top_k: int = 5
    score_threshold: float = 0.3
    vector_recall_k: int = 30
    bm25_recall_k: int = 30
    retrieval_candidate_multiplier: int = 10
    max_chunks_per_doc: int = 2
    bm25_index_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "vector_store" / "faiss_index" / "bm25_index.pkl"
    )
    reranker_model: str = field(
        default_factory=_default_reranker_model
    )
    reranker_enabled: bool = field(
        default_factory=lambda: _env_bool("TCM_ENABLE_RERANKER", True)
    )
    reranker_allow_download: bool = field(
        default_factory=lambda: _env_bool("TCM_RERANKER_ALLOW_DOWNLOAD", False)
    )
    reranker_batch_size: int = field(
        default_factory=lambda: _env_int("TCM_RERANKER_BATCH_SIZE", 4)
    )
    reranker_candidate_k: int = field(
        default_factory=lambda: _env_int("TCM_RERANKER_CANDIDATE_K", 30)
    )
    llm_mode: str = field(
        default_factory=lambda: os.getenv("LLM_MODE", "api").strip().lower()
    )
    llm_api_base: str = field(
        default_factory=lambda: os.getenv("LLM_API_BASE", "https://api.deepseek.com")
    )
    llm_api_key: str = field(default_factory=_llm_api_key, repr=False)
    llm_model_name: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL_NAME", "deepseek-v4-flash")
    )
    llm_temperature: float = field(
        default_factory=lambda: _env_float("LLM_TEMPERATURE", 0.1)
    )
    llm_max_tokens: int = field(
        default_factory=lambda: _env_int("LLM_MAX_TOKENS", 1000)
    )
    llm_timeout: float = field(
        default_factory=lambda: _env_float("LLM_TIMEOUT", 90.0)
    )
    log_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "logs" / "tcm_rag_qa.log"
    )


DEFAULT_SETTINGS = Settings()
