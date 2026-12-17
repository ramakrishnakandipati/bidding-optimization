"""CUDA XGBoost multi-stage tabular baseline (hist, device=cuda): CTR | CVR|click | Approval|application | Bounty."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xgboost as xgb

from ..data.features import xgb_matrix


class XGBFunnel:
    def __init__(self, cfg: dict, device: str = "cuda", seed: int = 42) -> None:
        self.cfg, self.device, self.seed = cfg, device, seed
        self.models: dict[str, xgb.XGBModel] = {}

    def _params(self) -> dict:
        c = self.cfg
        return dict(n_estimators=c["n_estimators"], max_depth=c["max_depth"], learning_rate=c["learning_rate"],
                    subsample=c["subsample"], colsample_bytree=c["colsample_bytree"], tree_method="hist",
                    device=self.device, random_state=self.seed, verbosity=0)

    def fit(self, cat: np.ndarray, cont: np.ndarray, click: np.ndarray, app: np.ndarray, approve: np.ndarray,
            approve_mask: np.ndarray, w: np.ndarray, bounty: np.ndarray, bounty_mask: np.ndarray) -> "XGBFunnel":
        X = xgb_matrix(cat, cont)
        self.models["ctr"] = xgb.XGBClassifier(**self._params(), eval_metric="logloss").fit(X, click)
        c = click > 0                                           # stage 2 only sees clicked traffic (classic sample-selection bias)
        self.models["cvr"] = xgb.XGBClassifier(**self._params(), eval_metric="logloss").fit(X[c], app[c])
        a = (app > 0) & (approve_mask > 0)                      # stage 3 only sees *decided* applications (IPW-weighted)
        self.models["approval"] = xgb.XGBClassifier(**self._params(), eval_metric="logloss").fit(X[a], approve[a], sample_weight=w[a])
        b = bounty_mask > 0
        self.models["bounty"] = xgb.XGBRegressor(**self._params()).fit(X[b], bounty[b])
        return self

    def predict(self, cat: np.ndarray, cont: np.ndarray) -> dict[str, np.ndarray]:
        X = xgb_matrix(cat, cont)
        return {"p_ctr": self.models["ctr"].predict_proba(X)[:, 1], "p_cvr": self.models["cvr"].predict_proba(X)[:, 1],
                "p_approval": self.models["approval"].predict_proba(X)[:, 1],
                "bounty": np.clip(self.models["bounty"].predict(X), 50, 500)}

    def save(self, directory: Path) -> None:
        for k, m in self.models.items():
            m.save_model(str(directory / f"xgb_{k}.json"))
