"""Post-hoc isotonic calibration (+ GPU lookup) and the ECOA / Fair-Lending disparate-impact audit."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss

from ..data.features import CAT_COLS, CONT_COLS, FEATURE_COLS, PROTECTED_COLS, PROTECTED_GROUPS

HEADS = ("ctr", "cvr", "approval")
Y_MIN = {"ctr": 1e-4, "cvr": 1e-3, "approval": 5e-3}


# ----------------------------------------------------------------------------- calibration
def ece(y: np.ndarray, p: np.ndarray, bins: int = 10, w: np.ndarray | None = None) -> float:
    """Expected calibration error with equal-mass bins."""
    if len(y) == 0:
        return float("nan")
    w = np.ones_like(p) if w is None else w
    order = np.argsort(p)
    tot, e = w.sum(), 0.0
    for idx in np.array_split(order, bins):
        if len(idx) == 0:
            continue
        ws = w[idx]
        e += ws.sum() / tot * abs(np.average(y[idx], weights=ws) - np.average(p[idx], weights=ws))
    return float(e)


def reliability_curve(y: np.ndarray, p: np.ndarray, bins: int = 10, w: np.ndarray | None = None) -> dict[str, list[float]]:
    w = np.ones_like(p) if w is None else w
    order = np.argsort(p)
    xs, ys, ns = [], [], []
    for idx in np.array_split(order, bins):
        if len(idx) == 0:
            continue
        xs.append(float(np.average(p[idx], weights=w[idx])))
        ys.append(float(np.average(y[idx], weights=w[idx])))
        ns.append(int(len(idx)))
    return {"mean_pred": xs, "frac_pos": ys, "n": ns}


class IsotonicTable:
    """Piecewise-linear isotonic map evaluated on-device with searchsorted (no host sync)."""

    def __init__(self, xs: np.ndarray, ys: np.ndarray) -> None:
        self.xs_np, self.ys_np = np.asarray(xs, np.float32), np.asarray(ys, np.float32)
        self._cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def apply(self, p: torch.Tensor) -> torch.Tensor:
        key = str(p.device)
        if key not in self._cache:
            self._cache[key] = (torch.from_numpy(self.xs_np).to(p.device), torch.from_numpy(self.ys_np).to(p.device))
        xs, ys = self._cache[key]
        if xs.numel() == 1:
            return ys[0].expand_as(p).clone()
        i = torch.searchsorted(xs, p.contiguous()).clamp(1, xs.numel() - 1)
        x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
        t = ((p - x0) / (x1 - x0).clamp_min(1e-12)).clamp(0, 1)
        return y0 + t * (y1 - y0)


class CalibratorSet:
    """Per-head isotonic calibrators; a head whose cross-fit says calibration does not help passes through raw."""

    def __init__(self, isos: dict[str, IsotonicRegression | None]) -> None:
        self.isos = isos
        self.tables = {h: (IsotonicTable(i.X_thresholds_, i.y_thresholds_) if i is not None else None) for h, i in isos.items()}

    def apply(self, head: str, p: torch.Tensor) -> torch.Tensor:
        t = self.tables.get(head)
        return p if t is None else t.apply(p)

    def apply_np(self, head: str, p: np.ndarray) -> np.ndarray:
        i = self.isos.get(head)
        return p if i is None else i.predict(p)

    def save(self, path: Path) -> None:
        joblib.dump(self.isos, path)

    @classmethod
    def load(cls, path: Path) -> "CalibratorSet":
        return cls(joblib.load(path))


def fit_calibrators(val: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], seed: int = 0) -> tuple[CalibratorSet, dict[str, Any]]:
    """val[head] = (p_raw, y, weight). Isotonic fit on the validation fold; a 2-fold cross-fit decides isotonic vs raw."""
    rng = np.random.default_rng(seed)
    isos: dict[str, IsotonicRegression | None] = {}
    report: dict[str, Any] = {}
    for h in HEADS:
        p, y, w = val[h]
        mk = lambda: IsotonicRegression(y_min=Y_MIN[h], y_max=1 - 1e-4, out_of_bounds="clip")  # noqa: E731
        fold = rng.random(len(p)) < 0.5
        gains = []
        for a, b in ((fold, ~fold), (~fold, fold)):
            if len(np.unique(y[a])) < 2 or b.sum() == 0:
                continue
            c = mk().fit(p[a], y[a], sample_weight=w[a])
            gains.append(log_loss(y[b], np.clip(p[b], 1e-6, 1 - 1e-6), sample_weight=w[b], labels=[0, 1]) -
                         log_loss(y[b], np.clip(c.predict(p[b]), 1e-6, 1 - 1e-6), sample_weight=w[b], labels=[0, 1]))
        gain = float(np.mean(gains)) if gains else float("-inf")
        use = gain > 0
        isos[h] = mk().fit(p, y, sample_weight=w) if use and len(np.unique(y)) > 1 else None
        report[h] = {"n_val": int(len(p)), "n_pos": int((y > 0).sum()), "crossfit_logloss_gain": gain,
                     "choice": "isotonic" if isos[h] is not None else "raw"}
    return CalibratorSet(isos), report


# ----------------------------------------------------------------------------- ECOA / Fair Lending
def assert_no_protected_features(feature_cols: Iterable[str] = FEATURE_COLS, tensor_width: int | None = None,
                                 expected_width: int | None = None) -> dict[str, Any]:
    cols = list(feature_cols) + list(CAT_COLS) + list(CONT_COLS)
    leaked = sorted({c for c in cols if c in PROTECTED_COLS or "protected" in c.lower() or "shadow" in c.lower()})
    width_ok = tensor_width is None or expected_width is None or tensor_width == expected_width
    return {"protected_columns": PROTECTED_COLS, "leaked_columns": leaked, "tensor_width": tensor_width,
            "expected_width": expected_width, "tensor_width_matches_schema": bool(width_ok),
            "passed": bool(not leaked and width_ok)}


def adverse_impact_ratio(selected: np.ndarray, groups: np.ndarray, reference: str | None = None) -> dict[str, Any]:
    """Selection-rate parity. AIR_g = rate_g / rate_reference (reference = highest-rate cohort unless given). Pass: min AIR >= 0.80."""
    rates = {g: float(selected[groups == g].mean()) for g in sorted(set(groups.tolist())) if (groups == g).any()}
    ref = reference or max(rates, key=rates.get)
    air = {g: (r / rates[ref] if rates[ref] > 0 else 1.0) for g, r in rates.items()}
    return {"selection_rate": rates, "reference_group": ref, "air": air, "min_air": float(min(air.values())),
            "n": {g: int((groups == g).sum()) for g in rates}}


def proxy_leakage_auc(score: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """One-vs-rest AUC of the bid score for predicting each cohort (0.5 = no proxy signal)."""
    from sklearn.metrics import roc_auc_score
    return {g: float(roc_auc_score((groups == g).astype(int), score)) for g in PROTECTED_GROUPS if 0 < (groups == g).sum() < len(groups)}


def ecoa_report(selected: np.ndarray, expected_value: np.ndarray, groups: np.ndarray, feature_check: dict[str, Any],
                air_threshold: float = 0.80) -> dict[str, Any]:
    sel = adverse_impact_ratio(selected.astype(float), groups)
    val_rate = {g: float(np.mean(expected_value[groups == g])) for g in sel["selection_rate"]}
    ref_v = max(val_rate.values()) or 1.0
    return {"feature_exclusion": feature_check, "selection_parity": sel,
            "mean_expected_value_cpm_by_group": val_rate,
            "value_parity_ratio": {g: v / ref_v for g, v in val_rate.items()},
            "proxy_leakage_auc": proxy_leakage_auc(expected_value, groups),
            "air_threshold": air_threshold, "air_passed": bool(sel["min_air"] >= air_threshold),
            "compliant": bool(feature_check["passed"] and sel["min_air"] >= air_threshold)}
