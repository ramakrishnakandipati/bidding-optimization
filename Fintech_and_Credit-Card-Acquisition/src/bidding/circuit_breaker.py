"""Publisher / SSP adverse-selection circuit breaker based on rolling Observed-to-Expected approval ratios.

OE = sum(observed approvals) / sum(predicted pApproval) over the last `window` decided applications.
  OE >= 0.65            -> OK        (multiplier 1.0)
  0.40 <= OE < 0.65     -> PENALTY   (bid multiplier = OE / 0.65, i.e. extra shading)
  OE < 0.40             -> THROTTLE  (hard stop on that publisher / SSP)
"""
from __future__ import annotations

import threading
from collections import defaultdict, deque
from typing import Any, Iterable

import numpy as np


class CircuitBreaker:
    def __init__(self, penalty_threshold: float = 0.65, throttle_threshold: float = 0.40, min_applications: int = 60,
                 window: int = 400, min_expected: float = 5.0) -> None:
        self.pt, self.tt, self.min_apps, self.window = penalty_threshold, throttle_threshold, min_applications, window
        self.min_expected = min_expected      # also require enough *expected* approvals so OE is not dominated by Poisson noise
        self._chunks: dict[tuple[str, str], deque] = defaultdict(deque)   # (dim, key) -> deque[(n, expected, observed)]
        self._lock = threading.RLock()

    @classmethod
    def from_config(cls, cfg: dict) -> "CircuitBreaker":
        b = cfg["breaker"]
        return cls(b["oe_penalty_threshold"], b["oe_throttle_threshold"], b["min_applications"], b["window"], b.get("min_expected_approvals", 5.0))

    # ------------------------------------------------------------------ recording
    def record(self, publisher: str, ssp: str, expected: float, observed: float, n_apps: int = 1) -> None:
        with self._lock:
            for k in (("publisher", publisher), ("ssp", ssp)):
                dq = self._chunks[k]
                dq.append((n_apps, float(expected), float(observed)))
                while sum(c[0] for c in dq) - dq[0][0] >= self.window and len(dq) > 1:
                    dq.popleft()

    def record_batch(self, publishers: Iterable[str], ssps: Iterable[str], expected: np.ndarray, observed: np.ndarray) -> None:
        pubs, ssps = np.asarray(list(publishers)), np.asarray(list(ssps))
        for key_arr in (pubs, ssps):
            for k in np.unique(key_arr):
                m = key_arr == k
                dim = "publisher" if key_arr is pubs else "ssp"
                with self._lock:
                    dq = self._chunks[(dim, str(k))]
                    dq.append((int(m.sum()), float(expected[m].sum()), float(observed[m].sum())))
                    while sum(c[0] for c in dq) - dq[0][0] >= self.window and len(dq) > 1:
                        dq.popleft()

    def inject_incentivized_spike(self, publisher: str, ssp: str, n_apps: int = 150, expected_rate: float = 0.42,
                                  observed_rate: float = 0.04) -> dict[str, Any]:
        """Simulate a bot / incentivised-traffic burst: many applications that the model expects to be approved but
        underwriting declines."""
        self.record(publisher, ssp, expected_rate * n_apps, observed_rate * n_apps, n_apps)
        return self.status(publisher, ssp)

    def reset(self) -> None:
        with self._lock:
            self._chunks.clear()

    # ------------------------------------------------------------------ querying
    def _oe(self, dim: str, key: str) -> tuple[float | None, int, float, float]:
        with self._lock:
            dq = self._chunks.get((dim, key))
            if not dq:
                return None, 0, 0.0, 0.0
            n = sum(c[0] for c in dq)
            e, o = sum(c[1] for c in dq), sum(c[2] for c in dq)
        return (o / e if e >= self.min_expected and n >= self.min_apps else None), n, e, o

    def _classify(self, oe: float | None) -> tuple[str, float]:
        if oe is None or oe >= self.pt:
            return "OK", 1.0
        if oe < self.tt:
            return "THROTTLE", 0.0
        return "PENALTY", float(max(oe / self.pt, 0.1))

    def status(self, publisher: str, ssp: str) -> dict[str, Any]:
        worst = ("OK", 1.0, None)
        for dim, key in (("publisher", publisher), ("ssp", ssp)):
            oe, *_ = self._oe(dim, key)
            st, mult = self._classify(oe)
            if mult < worst[1]:
                worst = (st, mult, oe)
        return {"status": worst[0], "multiplier": worst[1], "oe_ratio": worst[2]}

    def multipliers(self, publishers: Iterable[str], ssps: Iterable[str]) -> tuple[np.ndarray, np.ndarray]:
        pubs, ss = list(publishers), list(ssps)
        cache: dict[tuple[str, str], dict] = {}
        mult = np.ones(len(pubs), dtype=np.float32)
        thr = np.zeros(len(pubs), dtype=bool)
        for i, k in enumerate(zip(pubs, ss)):
            if k not in cache:
                cache[k] = self.status(*k)
            mult[i] = cache[k]["multiplier"]
            thr[i] = cache[k]["status"] == "THROTTLE"
        return mult, thr

    def snapshot(self) -> list[dict[str, Any]]:
        rows = []
        with self._lock:
            keys = sorted(self._chunks)
        for dim, key in keys:
            oe, n, e, o = self._oe(dim, key)
            st, mult = self._classify(oe)
            rows.append({"dimension": dim, "key": key, "applications": n, "expected_approvals": round(e, 2),
                         "observed_approvals": round(o, 2), "oe_ratio": None if oe is None else round(oe, 3),
                         "status": st, "bid_multiplier": round(mult, 3)})
        return rows
