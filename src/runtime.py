"""Runtime device selection and hardware status helpers."""

from __future__ import annotations

from typing import Any


def resolve_torch_device(preference: str = "auto") -> str:
    """Resolve auto/cuda/cpu to an available PyTorch device."""

    normalized = str(preference or "auto").strip().lower()
    if normalized not in {"auto", "cuda", "cpu"}:
        raise ValueError("TCM_DEVICE 仅支持 auto、cuda 或 cpu")
    try:
        import torch
    except ImportError:
        if normalized == "cuda":
            raise RuntimeError("未安装 PyTorch，无法使用 CUDA")
        return "cpu"
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("已指定 CUDA，但当前 PyTorch 环境无法使用 GPU")
        return "cuda"
    if normalized == "auto" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def runtime_device_info(preference: str = "auto") -> dict[str, Any]:
    """Return display-friendly runtime device information."""

    device = resolve_torch_device(preference)
    info: dict[str, Any] = {"device": device, "gpu_name": None, "vram_gb": None}
    if device == "cuda":
        import torch

        properties = torch.cuda.get_device_properties(0)
        info["gpu_name"] = properties.name
        info["vram_gb"] = round(properties.total_memory / 1024**3, 2)
    return info

