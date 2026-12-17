"""Post-hoc isotonic / Platt calibration (GPU-friendly interpolation) + live MMP multiplier store."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class IsotonicCalibrator:
    """Piecewise-linear isotonic map stored as knots; applied with torch ops (no CPU sync)."""

    def __init__(self, xs: np.ndarray | None = None, ys: np.ndarray | None = None) -> None:
        self.xs, self.ys = xs, ys

    def fit(self, p: np.ndarray, y: np.ndarray, min_pos: int = 20, y_min: float = 1e-6, y_max: float = 1 - 1e-6) -> "IsotonicCalibrator":
        if y.sum() < min_pos:
            self.xs = self.ys = None
            return self
        iso = IsotonicRegression(y_min=y_min, y_max=y_max, out_of_bounds="clip").fit(p, y)
        self.xs, self.ys = iso.X_thresholds_.astype(np.float32), iso.y_thresholds_.astype(np.float32)
        return self

    @property
    def fitted(self) -> bool:
        return self.xs is not None

    def to(self, device) -> "IsotonicCalibrator":
        self._tx = torch.as_tensor(self.xs, device=device) if self.fitted else None
        self._ty = torch.as_tensor(self.ys, device=device) if self.fitted else None
        return self

    def __call__(self, p: torch.Tensor) -> torch.Tensor:
        if not self.fitted:
            return p
        x, y = self._tx, self._ty
        idx = torch.searchsorted(x, p.contiguous()).clamp(1, len(x) - 1)
        x0, x1, y0, y1 = x[idx - 1], x[idx], y[idx - 1], y[idx]
        t = ((p - x0) / (x1 - x0).clamp_min(1e-12)).clamp(0, 1)
        return y0 + t * (y1 - y0)

    def to_dict(self) -> dict:
        return {"xs": None if self.xs is None else self.xs.tolist(), "ys": None if self.ys is None else self.ys.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "IsotonicCalibrator":
        return cls(None if d["xs"] is None else np.asarray(d["xs"], np.float32), None if d["ys"] is None else np.asarray(d["ys"], np.float32))


class PlattCalibrator:
    """Smooth monotone probability calibration: sigmoid(a * logit(p) + b) fitted by logistic regression."""

    def __init__(self, a: float | None = None, b: float | None = None) -> None:
        self.a, self.b = a, b

    @property
    def fitted(self) -> bool:
        return self.a is not None

    def fit(self, p: np.ndarray, y: np.ndarray, min_pos: int = 10) -> "PlattCalibrator":
        if y.sum() < min_pos:
            self.a = self.b = None
            return self
        self.a, self.b = platt_fit(p, y)
        self.a = float(np.clip(self.a, 0.3, 2.0))
        return self

    def to(self, device) -> "PlattCalibrator":
        return self

    def __call__(self, p: torch.Tensor) -> torch.Tensor:
        if not self.fitted:
            return p
        pc = p.clamp(1e-6, 1 - 1e-6)
        return torch.sigmoid(self.a * torch.log(pc / (1 - pc)) + self.b).clamp(1e-6, 1 - 1e-6)

    def to_dict(self) -> dict:
        return {"type": "platt", "a": self.a, "b": self.b}


class PowerCalibrator:
    """Smooth monotone LTV calibration y = a * x^b, fitted by Poisson deviance (handles zeros + heavy tails, shrinks over-confident tails when b < 1)."""

    def __init__(self, a: float | None = None, b: float | None = None) -> None:
        self.a, self.b = a, b

    @property
    def fitted(self) -> bool:
        return self.a is not None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PowerCalibrator":
        from scipy.optimize import minimize
        lx = np.log(np.clip(x, 1e-3, None))

        def dev(th):
            la, b = th
            mu = np.exp(la + b * lx)
            return float(np.mean(mu - y * (la + b * lx)))

        r = minimize(dev, x0=[0.0, 1.0], bounds=[(-3, 3), (0.3, 1.5)], method="L-BFGS-B")
        self.a, self.b = float(np.exp(r.x[0])), float(r.x[1])
        return self

    def to(self, device) -> "PowerCalibrator":
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if not self.fitted:
            return x
        return self.a * x.clamp_min(1e-3) ** self.b

    def to_dict(self) -> dict:
        return {"type": "power", "a": self.a, "b": self.b}


def load_calibrator(d: dict):
    """Rebuild a calibrator from its JSON dict (isotonic dicts carry no type tag)."""
    t = d.get("type", "isotonic")
    if t == "platt":
        return PlattCalibrator(d["a"], d["b"])
    if t == "power":
        return PowerCalibrator(d["a"], d["b"])
    return IsotonicCalibrator.from_dict(d)


def platt_fit(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Platt scaling on logit(p): returns (a, b) for sigmoid(a*logit + b)."""
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None]
    lr = LogisticRegression(C=1e4).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def expected_calibration_error(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


class LiveMultipliers:
    """Online multipliers updated from MMP postback cohorts (EMA of observed/predicted ratios)."""

    def __init__(self, alpha: float = 0.35, lo: float = 0.5, hi: float = 2.0) -> None:
        self.alpha, self.lo, self.hi = alpha, lo, hi
        self.pipm, self.ltv, self.n_updates, self.history = 1.0, 1.0, 0, []

    def update(self, ratio_pipm: float | None, ratio_ltv: float | None) -> dict:
        if ratio_pipm and np.isfinite(ratio_pipm):
            self.pipm = float(np.clip((1 - self.alpha) * self.pipm + self.alpha * self.pipm * ratio_pipm, self.lo, self.hi))
        if ratio_ltv and np.isfinite(ratio_ltv):
            self.ltv = float(np.clip((1 - self.alpha) * self.ltv + self.alpha * self.ltv * ratio_ltv, self.lo, self.hi))
        self.n_updates += 1
        self.history.append({"n": self.n_updates, "pipm": self.pipm, "ltv": self.ltv})
        return self.state()

    def state(self) -> dict:
        return {"pipm_multiplier": self.pipm, "ltv_multiplier": self.ltv, "n_updates": self.n_updates}

    def reset(self) -> None:
        self.pipm, self.ltv, self.n_updates, self.history = 1.0, 1.0, 0, []
