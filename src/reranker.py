"""Optional BGE cross-encoder reranking with deterministic fallback."""

from __future__ import annotations

from typing import Any

from .config import DEFAULT_SETTINGS
from .logger import LOGGER
from .runtime import resolve_torch_device


class BGEReranker:
    """Lazy BGE reranker that falls back without breaking retrieval."""

    def __init__(
        self,
        model_name_or_path: str,
        enabled: bool = True,
        allow_download: bool = False,
        batch_size: int = 4,
        device: str = DEFAULT_SETTINGS.runtime_device,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self.enabled = bool(enabled)
        self.allow_download = bool(allow_download)
        self.batch_size = max(1, int(batch_size))
        self.device_preference = device
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._device: Any | None = None
        self._load_error: str | None = None

    @property
    def status(self) -> str:
        if not self.enabled:
            return "disabled"
        if self._model is not None:
            return "ready"
        if self._load_error:
            return f"fallback: {self._load_error}"
        return "not_loaded"

    def _load(self) -> None:
        if not self.enabled or self._model is not None or self._load_error is not None:
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            local_files_only = not self.allow_download
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name_or_path,
                local_files_only=local_files_only,
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name_or_path,
                local_files_only=local_files_only,
            )
            self._device = torch.device(resolve_torch_device(self.device_preference))
            if self._device.type == "cuda":
                self._model.half()
            self._model.to(self._device)
            self._model.eval()
            LOGGER.info("Reranker 加载完成：%s (%s)", self.model_name_or_path, self._device)
        except Exception as exc:
            self._load_error = str(exc)
            LOGGER.warning(
                "Reranker 加载失败，自动使用混合检索综合排序：%s", self._load_error
            )

    def rerank(
        self,
        question: str,
        candidates: list[dict[str, Any]],
        top_k: int,
        search_scope: str = "all",
    ) -> list[dict[str, Any]]:
        """Rerank candidates with BGE, or sort by fallback_score on failure."""

        if not candidates or top_k <= 0:
            return []
        self._load()
        if self._model is None:
            ranked = []
            for candidate in candidates:
                item = dict(candidate)
                item["reranker_used"] = False
                item["rerank_score"] = float(item.get("fallback_score", 0.0))
                ranked.append(item)
            ranked.sort(key=lambda item: item["rerank_score"], reverse=True)
            return ranked[:top_k]

        try:
            import torch

            scored: list[dict[str, Any]] = []
            for start in range(0, len(candidates), self.batch_size):
                batch = candidates[start : start + self.batch_size]
                encoded = self._tokenizer(
                    [question] * len(batch),
                    [str(item.get("content", "")) for item in batch],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self._device) for key, value in encoded.items()}
                with torch.inference_mode(), torch.autocast(
                    device_type=self._device.type,
                    enabled=self._device.type == "cuda",
                    dtype=torch.float16,
                ):
                    logits = self._model(**encoded).logits.view(-1).float()
                    probabilities = torch.sigmoid(logits).cpu().tolist()
                for candidate, probability in zip(batch, probabilities):
                    item = dict(candidate)
                    item["reranker_used"] = True
                    item["reranker_model_score"] = float(probability)
                    # Cross-encoder scores are powerful but not calibrated across
                    # all TCM query styles. Keep hybrid recall evidence as a guard.
                    item["rerank_score"] = (
                        float(probability) * 0.65
                        + float(item.get("fallback_score", 0.0)) * 0.35
                    )
                    scored.append(item)
            scored.sort(key=lambda item: item["rerank_score"], reverse=True)
            return scored[:top_k]
        except Exception as exc:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            self._load_error = f"推理失败: {exc}"
            self._model = None
            self._tokenizer = None
            LOGGER.warning("Reranker 推理失败，自动降级：%s", exc)
            return self.rerank(question, candidates, top_k, search_scope)
