"""Logging setup using Rich for clean CLI diagnostics."""

from __future__ import annotations

import logging
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

_CONSOLE = Console(stderr=True)


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Configure application logger with Rich console output and optional file sink."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)

    root_logger = logging.getLogger("youtube_agent")
    root_logger.setLevel(numeric_level)
    root_logger.handlers.clear()
    root_logger.propagate = False

    rich_handler = RichHandler(
        console=_CONSOLE,
        show_time=False,
        show_path=False,
        markup=True,
        rich_tracebacks=True,
    )
    rich_handler.setLevel(numeric_level)
    rich_handler.setFormatter(logging.Formatter("%(message)s"))
    root_logger.addHandler(rich_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
        )
        root_logger.addHandler(file_handler)

    # Suppress overly verbose HTTP client logs unless explicitly in DEBUG
    httpx_level = logging.INFO if numeric_level == logging.DEBUG else logging.WARNING
    logging.getLogger("httpx").setLevel(httpx_level)
    logging.getLogger("httpcore").setLevel(httpx_level)

    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the `youtube_agent` namespace."""
    return logging.getLogger(f"youtube_agent.{name}")
