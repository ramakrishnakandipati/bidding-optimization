"""Structured JSON + file logging into output/logs/."""
from __future__ import annotations
import json, logging, sys, time
from .gpu_utils import OUT


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        d = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(r.created)),
             "level": r.levelname, "logger": r.name, "msg": r.getMessage()}
        extra = getattr(r, "extra_fields", None)
        if extra:
            d.update(extra)
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)
        return json.dumps(d, default=str)


def get_logger(name: str, logfile: str = "pipeline.log") -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(OUT / "logs" / logfile, encoding="utf-8")
    fh.setFormatter(JsonFormatter())
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%H:%M:%S"))
    log.addHandler(fh); log.addHandler(sh); log.propagate = False
    return log
