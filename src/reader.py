"""Optional extractive question-answering reader.

The reader is deliberately lazy and fault tolerant. Importing this module must
not trigger model loading, and a missing fine-tuned model should not break the
RAG application.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import DEFAULT_SETTINGS
from .logger import LOGGER
from .runtime import resolve_torch_device


class QAReader:
    """Lazy wrapper around a Transformers question-answering pipeline."""

    def __init__(
        self,
        model_name_or_path: str,
        device: str = DEFAULT_SETTINGS.runtime_device,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.device_preference = device
        self._pipeline: Any | None = None
        self._load_error: str | None = None

    @staticmethod
    def missing_model_message(model_path: str | Path | None = None) -> str:
        """Return the standard message shown when the local Reader is absent."""

        suffix = f" ({model_path})" if model_path else ""
        return f"Reader model not found{suffix}. Please run train_reader.py first."

    @staticmethod
    def _normalize_result(
        answer: str = "",
        confidence: float = 0.0,
        start: int = -1,
        end: int = -1,
        error: str | None = None,
    ) -> dict[str, Any]:
        """Normalize all Reader outputs to one stable schema."""

        return {
            "answer": str(answer or "").strip(),
            "confidence": float(confidence or 0.0),
            "start": int(start) if start is not None else -1,
            "end": int(end) if end is not None else -1,
            "source": "reader",
            "error": error,
        }

    @staticmethod
    def _looks_like_local_path(value: str) -> bool:
        """Heuristically determine whether a model string should be local."""

        path = Path(value)
        return path.is_absolute() or "\\" in value or value.startswith(".")

    @staticmethod
    def _has_model_files(model_path: Path) -> bool:
        """Check the minimum HuggingFace files needed for local loading."""

        return model_path.exists() and model_path.is_dir() and (model_path / "config.json").exists()

    def _load(self) -> None:
        if self._pipeline is not None or self._load_error is not None:
            return
        model_path = Path(self.model_name_or_path)
        if self._looks_like_local_path(self.model_name_or_path) and not self._has_model_files(model_path):
            self._load_error = self.missing_model_message(model_path)
            return
        try:
            from transformers import pipeline

            device = resolve_torch_device(self.device_preference)
            self._pipeline = pipeline(
                "question-answering",
                model=self.model_name_or_path,
                tokenizer=self.model_name_or_path,
                device=0 if device == "cuda" else -1,
            )
            LOGGER.info("Reader 模型加载完成：%s (%s)", self.model_name_or_path, device)
        except Exception as exc:
            self._load_error = f"Reader 模型加载失败: {exc}"
            LOGGER.exception(self._load_error)

    def extract_answer(self, question: str, context: str) -> dict[str, Any]:
        """Extract an answer span from ``question + context``.

        Returns:
            A dict with ``answer``, ``confidence``, ``start``, ``end``,
            ``source`` and ``error``. The method never raises for model loading
            or inference failures, so callers can safely fall back to RAG.
        """

        if not str(question).strip() or not str(context).strip():
            return self._normalize_result(error="问题和上下文不能为空")
        self._load()
        if self._load_error:
            return self._normalize_result(error=self._load_error)
        try:
            result = self._pipeline(question=question, context=context)
            return self._normalize_result(
                answer=str(result.get("answer", "")).strip(),
                confidence=float(result.get("score", 0.0)),
                start=int(result.get("start", -1)),
                end=int(result.get("end", -1)),
                error=None,
            )
        except Exception as exc:
            LOGGER.exception("Reader 推理失败: %s", exc)
            return self._normalize_result(error=f"Reader 推理失败: {exc}")

    def answer(self, question: str, context: str) -> dict[str, Any]:
        """Backward-compatible alias for older pipeline code and tests."""

        return self.extract_answer(question, context)
