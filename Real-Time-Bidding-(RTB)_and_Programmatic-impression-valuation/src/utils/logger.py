"""Centralized rotating-file + JSONL structured logging."""
from __future__ import annotations
import json
import logging
import threading
import time
from logging.handlers import RotatingFileHandler
from typing import Any
from .io_utils import out_dir

_lock = threading.Lock()


def get_logger(name: str = "rtb", logfile: str = "pipeline.log") -> logging.Logger:
    log = logging.getLogger(name + ":" + logfile)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    fh = RotatingFileHandler(out_dir("logs") / logfile, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    log.propagate = False
    return log


class JsonlLogger:
    """Thread-safe append-only JSONL writer in output/logs/."""

    def __init__(self, filename: str, truncate: bool = False):
        self.path = out_dir("logs") / filename
        if truncate:
            self.path.write_text("", encoding="utf-8")

    def write(self, **record: Any) -> None:
        record.setdefault("ts", time.time())
        line = json.dumps(record, default=float)
        with _lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
