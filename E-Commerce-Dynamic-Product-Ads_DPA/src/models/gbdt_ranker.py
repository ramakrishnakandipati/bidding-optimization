"""GPU XGBoost multi-objective baseline (tree_method=hist, device=cuda)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from ..utils.gpu_utils import SEED, log_gpu_telemetry, xgb_device
from ..utils.logger import get_logger

log = get_logger("dpa.xgb")


class GBDTRanker:
    """Four boosters: click, purchase(ctcvr, entire space), return|purchase, margin|purchase."""

    TARGETS = ["ctr", "ctcvr", "ret", "margin"]

    def __init__(self, cfg: dict):
        x = cfg["ranker"]["xgb"]
        self.device = xgb_device(cfg)
        self.base = dict(n_estimators=x["n_estimators"], max_depth=x["max_depth"], learning_rate=x["learning_rate"],
                         subsample=x["subsample"], colsample_bytree=x["colsample_bytree"], tree_method="hist",
                         device=self.device, random_state=SEED, n_jobs=4)
        self.models: dict[str, xgb.XGBModel] = {}
        self.cols: list[str] = []

    def fit(self, store: pd.DataFrame, cols: list[str]) -> "GBDTRanker":
        self.cols = cols
        tr = store[store.split == "train"]
        va = store[store.split == "val"]
        pur = tr[tr.purchase == 1]
        pur_v = va[va.purchase == 1]
        spec = {
            "ctr": (xgb.XGBClassifier, tr, tr.click, va, va.click, {"eval_metric": "logloss"}),
            "ctcvr": (xgb.XGBClassifier, tr, tr.purchase, va, va.purchase, {"eval_metric": "logloss"}),
            "ret": (xgb.XGBClassifier, pur, pur.returned, pur_v, pur_v.returned,
                    {"eval_metric": "logloss", "max_depth": 3, "n_estimators": 150}),
            "margin": (xgb.XGBRegressor, pur, pur.basket_margin, pur_v, pur_v.basket_margin,
                       {"eval_metric": "rmse", "max_depth": 3, "n_estimators": 200}),
        }
        for name, (cls, d, y, dv, yv, over) in spec.items():
            m = cls(**{**self.base, **over, "early_stopping_rounds": 20})
            m.fit(d[cols], y, eval_set=[(dv[cols], yv)], verbose=False)
            self.models[name] = m
            log.info("xgb[%s] device=%s best_iter=%s", name, self.device, getattr(m, "best_iteration", None))
        log_gpu_telemetry("xgb_train_done", xgb_device=self.device)
        return self

    def predict(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        X = X[self.cols]
        p_ctr = self.models["ctr"].predict_proba(X)[:, 1]
        p_ctcvr = self.models["ctcvr"].predict_proba(X)[:, 1]
        return {"pctr": p_ctr, "pctcvr": p_ctcvr, "pcvr": np.clip(p_ctcvr / np.maximum(p_ctr, 1e-6), 0, 1),
                "pret": self.models["ret"].predict_proba(X)[:, 1], "margin": self.models["margin"].predict(X)}

    def importance(self) -> pd.DataFrame:
        rows = []
        for n, m in self.models.items():
            for c, v in zip(self.cols, m.feature_importances_):
                rows.append({"task": n, "feature": c, "importance": float(v)})
        return pd.DataFrame(rows)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for n, m in self.models.items():
            m.save_model(directory / f"xgb_{n}.json")
        with open(directory / "xgb_cols.json", "w") as f:
            json.dump(self.cols, f)
