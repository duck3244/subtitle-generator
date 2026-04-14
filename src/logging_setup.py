"""Centralized logging configuration with rotation."""

import logging
import logging.handlers
from pathlib import Path

_DEF_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_DEF_DATEFMT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: str = "INFO",
    log_dir: str = None,
    filename: str = "app.log",
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
) -> None:
    """Configure root logger with console + optional rotating file handler.

    Idempotent: calling more than once replaces existing handlers so reruns
    inside long-lived processes (e.g. Streamlit) don't accumulate duplicates.
    """
    root = logging.getLogger()
    root.setLevel(level)

    for h in list(root.handlers):
        root.removeHandler(h)

    formatter = logging.Formatter(_DEF_FORMAT, datefmt=_DEF_DATEFMT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            log_path / filename,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    # Quiet down noisy third parties
    for noisy in ("urllib3", "httpx", "speechbrain"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
