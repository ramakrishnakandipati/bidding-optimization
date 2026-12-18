"""Dual console + file logger and JSONL structured logging."""
import json
import logging
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from .config import ROOT, load_config

_lock = threading.Lock()


def _logs_dir():
    d = ROOT / load_config()["paths"]["logs"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_logger(name="pipeline", logs_dir=None):
    lg = logging.getLogger(name)
    if lg.handlers:
        return lg
    lg.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    lg.addHandler(sh)
    d = Path(logs_dir) if logs_dir else _logs_dir()
    fh = logging.FileHandler(d / "pipeline.log", encoding="utf-8")
    fh.setFormatter(fmt)
    lg.addHandler(fh)
    lg.propagate = False
    return lg


def jsonl_append(filename, record, logs_dir=None):
    d = Path(logs_dir) if logs_dir else _logs_dir()
    rec = {"ts": datetime.now(timezone.utc).isoformat(), **record}
    with _lock, open(d / filename, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def read_jsonl_tail(filename, n=20, logs_dir=None):
    p = (Path(logs_dir) if logs_dir else _logs_dir()) / filename
    if not p.exists():
        return []
    lines = p.read_text(encoding="utf-8").splitlines()[-n:]
    out = []
    for l in lines:
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    return out
