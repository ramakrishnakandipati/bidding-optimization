"""GPU XGBoost 3-stage hurdle pipeline (hist + device=cuda)."""
from __future__ import annotations

import joblib
import numpy as np
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression


class XGBHurdle:
    name = "xgboost"

    def __init__(self, params: dict, device: str = "cuda", tweedie_p: float = 1.5, seed: int = 42):
        self.p, self.device, self.tweedie_p, self.seed = params, device, tweedie_p, seed
        self.iso_cancel = self.iso_repeat = None
        self.margin_scale = 1.0

    def _common(self):
        return dict(tree_method="hist", device=self.device, n_estimators=self.p["n_estimators"],
                    max_depth=self.p["max_depth"], learning_rate=self.p["learning_rate"],
                    subsample=self.p["subsample"], colsample_bytree=self.p["colsample_bytree"],
                    min_child_weight=self.p["min_child_weight"], random_state=self.seed,
                    early_stopping_rounds=self.p["early_stopping_rounds"])

    def fit(self, Xtr, tr, Xva, va, w_tr=None):
        """tr / va: dicts with is_cancelled, has_repeat, margin arrays."""
        kw = self._common()
        self.m_cancel = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **kw)
        self.m_cancel.fit(Xtr, tr["is_cancelled"], eval_set=[(Xva, va["is_cancelled"])], verbose=False)

        a, b = tr["is_cancelled"] == 0, va["is_cancelled"] == 0
        self.m_repeat = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **kw)
        self.m_repeat.fit(Xtr[a], tr["has_repeat"][a], sample_weight=None if w_tr is None else w_tr[a],
                          eval_set=[(Xva[b], va["has_repeat"][b])], verbose=False)

        a2 = a & (tr["has_repeat"] == 1)
        b2 = b & (va["has_repeat"] == 1)
        self.m_margin = xgb.XGBRegressor(objective="reg:tweedie", tweedie_variance_power=self.tweedie_p,
                                         eval_metric=f"tweedie-nloglik@{self.tweedie_p}", **kw)
        self.m_margin.fit(Xtr[a2], tr["margin"][a2], eval_set=[(Xva[b2], va["margin"][b2])], verbose=False)

        # post-hoc calibration on validation
        self.iso_cancel = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            self.m_cancel.predict_proba(Xva)[:, 1], va["is_cancelled"])
        self.iso_repeat = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            self.m_repeat.predict_proba(Xva[b])[:, 1], va["has_repeat"][b])
        raw = self.m_margin.predict(Xva[b2])
        self.margin_scale = float(va["margin"][b2].sum() / max(raw.sum(), 1e-9))
        return self

    def predict(self, X) -> dict:
        return {
            "p_cancel": self.iso_cancel.predict(self.m_cancel.predict_proba(X)[:, 1]),
            "p_repeat": self.iso_repeat.predict(self.m_repeat.predict_proba(X)[:, 1]),
            "e_margin": self.m_margin.predict(X) * self.margin_scale,
            "p_cancel_raw": self.m_cancel.predict_proba(X)[:, 1],
            "p_repeat_raw": self.m_repeat.predict_proba(X)[:, 1],
        }

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "XGBHurdle":
        return joblib.load(path)

    def set_device(self, device: str):
        """Serve on a different device than trained on (e.g. cuda -> cpu fallback)."""
        self.device = device
        for m in (self.m_cancel, self.m_repeat, self.m_margin):
            m.set_params(device=device)
