"""Logging utilities."""

from __future__ import annotations

import logging
import sys

from rent_prediction.config import ProjectConfig


def setup_logger(
    name: str,
    config: ProjectConfig,
    log_file: str | None = None,
) -> logging.Logger:
    """Configure and return a module-level logger."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    log_level = getattr(
        logging,
        str(config.logging.get("level", "INFO")).upper(),
        logging.INFO,
    )
    logger.setLevel(log_level)

    formatter = logging.Formatter(
        fmt=config.logging.get(
            "format",
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        ),
        datefmt=config.logging.get("date_format", "%Y-%m-%d %H:%M:%S"),
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file:
        file_path = config.logs_dir / log_file
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a logger by name."""
    return logging.getLogger(name)
