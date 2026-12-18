"""GPU XGBoost parity- & scarcity-aware pCTR / pCVR (monotone in price gap)."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss

from ..utils.gpu_utils import OUT, xgb_device
from ..utils.logger import get_logger

log = get_logger("xgb")

FEATURES = ["price_gap_pct", "is_price_leader", "auction_price_rank", "load_factor", "days_to_expiration",
            "remaining_units", "total_capacity", "unit_net_margin", "self_price", "pickup_last_7d",
            "organic_demand_forecast", "is_hospitality"]
MONO = {"price_gap_pct": -1, "is_price_leader": 1, "auction_price_rank": -1}


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    X = df.copy()
    if "is_hospitality" not in X:
        X["is_hospitality"] = (X["vertical"] == "hospitality_room").astype(float)
    return X[FEATURES].astype(np.float32)


def feature_matrix(d) -> np.ndarray:
    """Same as feature_frame but for a dict of numpy arrays (no pandas overhead)."""
    n = len(d["self_price"])
    cols = []
    for f in FEATURES:
        if f == "is_hospitality":
            v = np.asarray(d["is_hospitality"], np.float32) if "is_hospitality" in d else (np.asarray(d["vertical"]) == "hospitality_room").astype(np.float32)
        else:
            v = np.asarray(d[f], np.float32)
        cols.append(np.broadcast_to(v, (n,)))
    return np.column_stack(cols).astype(np.float32)


def expected_calibration_error(y, p, bins=10) -> float:
    y = np.asarray(y); p = np.asarray(p); edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1); ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def calibration_curve(y, p, bins=10):
    y = np.asarray(y); p = np.asarray(p); q = np.quantile(p, np.linspace(0, 1, bins + 1))
    q[0] -= 1e-9; q[-1] += 1e-9; idx = np.clip(np.digitize(p, q) - 1, 0, bins - 1)
    return [{"pred": float(p[idx == b].mean()), "obs": float(y[idx == b].mean()), "n": int((idx == b).sum())}
            for b in range(bins) if (idx == b).any()]


def clf_metrics(y, p) -> dict:
    return {"logloss": float(log_loss(y, p, labels=[0, 1])), "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "ece": expected_calibration_error(y, p),
            "n": int(len(y)), "positive_rate": float(np.mean(y))}


class ParityXGB:
    def __init__(self, cfg: dict):
        self.cfg = cfg; self.device = xgb_device(); self.models: dict[str, xgb.XGBClassifier] = {}; self.metrics: dict = {}

    def _new(self):
        x = self.cfg["xgb"]
        mc = "(" + ",".join(str(MONO.get(f, 0)) for f in FEATURES) + ")"
        return xgb.XGBClassifier(tree_method="hist", device=self.device, n_estimators=x["n_estimators"],
                                 max_depth=x["max_depth"], learning_rate=x["learning_rate"], subsample=0.85,
                                 colsample_bytree=0.9, min_child_weight=5, reg_lambda=2.0, monotone_constraints=mc,
                                 eval_metric="logloss", early_stopping_rounds=30, random_state=self.cfg["seed"])

    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        out = {}
        for name, flt in (("pctr", None), ("pcvr", "clicked")):
            tr = train if flt is None else train[train[flt] == 1]; va = val if flt is None else val[val[flt] == 1]
            ycol = "clicked" if name == "pctr" else "converted"
            m = self._new(); m.fit(feature_frame(tr), tr[ycol], eval_set=[(feature_frame(va), va[ycol])], verbose=False)
            p = m.predict_proba(feature_frame(va))[:, 1]
            out[name] = clf_metrics(va[ycol].values, p); out[name]["calibration"] = calibration_curve(va[ycol].values, p)
            out[name]["best_iteration"] = int(m.best_iteration); self.models[name] = m
            log.info("xgb[%s] on %s: %s", name, self.device, {k: round(v, 4) for k, v in out[name].items() if isinstance(v, float)})
        self.metrics = out
        return out

    def _cpu(self, name):
        key = f"_cpu_{name}"
        if not hasattr(self, key):
            m = self.models[name]; b = m.get_booster().copy(); b.set_param({"device": "cpu"})
            setattr(self, key, b)
        return getattr(self, key)

    def predict(self, name: str, df, small: bool = False) -> np.ndarray:
        """df: DataFrame or dict of numpy arrays."""
        if isinstance(df, pd.DataFrame):
            X = feature_frame(df).values
            Xf = feature_frame(df)
        else:
            X = feature_matrix(df); Xf = X
        if small:                                     # low-latency single-item path on CPU
            bi = getattr(self.models[name], "best_iteration", None)
            ir = (0, int(bi) + 1) if bi is not None else (0, 0)
            return np.clip(self._cpu(name).inplace_predict(X, iteration_range=ir, validate_features=False), 1e-6, 1 - 1e-6)
        return self.models[name].predict_proba(Xf)[:, 1]

    def save(self):
        for n, m in self.models.items():
            m.save_model(OUT / "models" / f"xgb_{n}.json")

    @classmethod
    def load(cls, cfg):
        o = cls(cfg)
        for n in ("pctr", "pcvr"):
            m = o._new(); m.load_model(OUT / "models" / f"xgb_{n}.json"); o.models[n] = m
        return o
