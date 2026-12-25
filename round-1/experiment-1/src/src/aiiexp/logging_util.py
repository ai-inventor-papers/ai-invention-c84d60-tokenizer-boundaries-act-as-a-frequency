from __future__ import annotations

import logging
import sys
from pathlib import Path
from loguru import logger


def setup_logger(log_dir: Path, name: str = "run") -> Path:
    """Loguru to stdout and a rotating file (aii-python convention)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss} | {level:<7} | {message}")
    log_path = log_dir / f"{name}.log"
    logger.add(
        str(log_path),
        level="INFO",
        rotation="20 MB",
        retention=5,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<7} | {message}",
    )
    return log_path


def now_iso() -> str:
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).isoformat()
