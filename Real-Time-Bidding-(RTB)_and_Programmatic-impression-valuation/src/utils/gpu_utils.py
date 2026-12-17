"""Device detection, AMP context, CUDA timers, VRAM telemetry."""
from __future__ import annotations
import contextlib
import time
from typing import Any
import torch


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def amp_ctx(enabled: bool = True):
    """Autocast context on CUDA; no-op on CPU."""
    if enabled and torch.cuda.is_available():
        return torch.amp.autocast("cuda", dtype=amp_dtype())
    return contextlib.nullcontext()


def make_scaler() -> torch.amp.GradScaler:
    """GradScaler only needed for fp16; disabled for bf16/CPU."""
    use = torch.cuda.is_available() and amp_dtype() == torch.float16
    return torch.amp.GradScaler("cuda", enabled=use)


def maybe_compile(model: torch.nn.Module) -> torch.nn.Module:
    """torch.compile where supported (needs Triton); else eager."""
    try:
        import triton  # noqa: F401
        return torch.compile(model)  # type: ignore[return-value]
    except Exception:
        return model


def gpu_telemetry() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"cuda_available": False, "device": "cpu", "vram_allocated_mb": 0.0,
                "vram_reserved_mb": 0.0, "vram_total_mb": 0.0, "torch": torch.__version__}
    p = torch.cuda.get_device_properties(0)
    return {"cuda_available": True, "device": p.name, "torch": torch.__version__,
            "cuda_version": torch.version.cuda,
            "vram_allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 2),
            "vram_reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 2),
            "vram_total_mb": round(p.total_memory / 2**20, 2)}


class StageTimer:
    """Stage latency timer in ms. Synchronizes CUDA so GPU work is included."""

    def __init__(self) -> None:
        self.cuda = torch.cuda.is_available()
        self.t: dict[str, float] = {}
        self._start = 0.0

    def _sync(self) -> None:
        if self.cuda:
            torch.cuda.synchronize()

    def start(self) -> None:
        self._sync()
        self._start = time.perf_counter()

    def lap(self, name: str) -> None:
        self._sync()
        now = time.perf_counter()
        self.t[name] = (now - self._start) * 1000.0
        self._start = now


@contextlib.contextmanager
def cuda_timer(out: dict[str, float], key: str):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out[key] = (time.perf_counter() - t0) * 1000.0
