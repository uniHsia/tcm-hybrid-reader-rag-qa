"""Logging helpers used by command-line tools and application modules."""

from __future__ import annotations

import logging
from pathlib import Path

from .config import DEFAULT_SETTINGS


def setup_logging(
    level: int = logging.INFO, log_path: Path | str | None = None
) -> logging.Logger:
    """Configure console and file logging once and return the project logger."""

    logger = logging.getLogger("tcm_rag_qa")
    logger.setLevel(level)
    logger.propagate = False
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    target = Path(log_path or DEFAULT_SETTINGS.log_path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(target, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as exc:
        logger.warning("无法创建日志文件 %s: %s", target, exc)
    return logger


LOGGER = setup_logging()

