"""Stage 1: GPU XGBoost D0/D1 telemetry teacher -> D7/D30 pseudo-labels for immature cohorts.

Per horizon h in {7, 30} the teacher family is:
  total  : regressor on total LTV (impression-time + D0/D1 telemetry)   -> reported R^2 (must be > 0.70 on D30)
  payer  : classifier P(IAP > 0)
  iap    : regressor on log(IAP) among payers
  iaa    : regressor on IAA
Pseudo ZILLN label  y_iap = exp(iap_hat) if payer_prob > 0.5 else 0,  pseudo IAA = iaa_hat.
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

from ..data.features import CAT_COLS, HIGH_CARD, LOW_CARD, TELEMETRY_COLS
from ..utils.device import out_dir, save_json, xgb_device
from ..utils.logger import get_logger

log = get_logger("ua.teacher")


def teacher_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Impression-time + telemetry features. High-cardinality ids are replaced by frequency-agnostic numeric codes
    (publisher index), low-card categoricals are XGBoost-native categoricals."""
    X = pd.DataFrame(index=df.index)
    for c in LOW_CARD:
        X[c] = pd.Categorical(df[c].astype(str))
    X["hour_of_day"] = df["hour_of_day"].astype(float)
    X["floor_price_ecpm"] = df["floor_price_ecpm"].astype(float)
    for c in HIGH_CARD:                     # numeric code keeps trees cheap; informative only through splits
        X[c + "_code"] = df[c].str.extract(r"(\d+)$")[0].astype(float)
    for c in TELEMETRY_COLS:
        X[c] = df[c].astype(float)
    return X


def _params(cfg: dict, objective: str) -> dict:
    t = cfg["teacher"]
    return dict(device=xgb_device(cfg), tree_method="hist", n_estimators=t["n_estimators"], max_depth=t["max_depth"],
                learning_rate=t["learning_rate"], subsample=t["subsample"], colsample_bytree=t["colsample_bytree"],
                enable_categorical=True, objective=objective, random_state=cfg["seed"], min_child_weight=2, reg_lambda=t.get("reg_lambda", 1.0), verbosity=0)


class Teacher:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.models: dict[int, dict] = {}
        self.categories: dict[str, list[str]] = {}
        self.sigma_res: dict[int, float] = {}

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = teacher_matrix(df)
        for c in LOW_CARD:
            X[c] = pd.Categorical(df[c].astype(str), categories=self.categories[c]) if c in self.categories else X[c]
        return X

    def fit(self, train: pd.DataFrame) -> "Teacher":
        """train: matured installers with true labels."""
        self.categories = {c: sorted(train[c].astype(str).unique()) for c in LOW_CARD}
        X = self._X(train)
        for h in (7, 30):
            iap, iaa, ltv = train[f"iap_d{h}"].to_numpy(), train[f"iaa_d{h}"].to_numpy(), train[f"ltv_d{h}"].to_numpy()
            m = {}
            m["total"] = xgb.XGBRegressor(**_params(self.cfg, "reg:squarederror")).fit(X, ltv)
            m["payer"] = xgb.XGBClassifier(**_params(self.cfg, "binary:logistic")).fit(X, (iap > 0).astype(int))
            pay = iap > 0
            p = _params(self.cfg, "reg:squarederror"); p.update(n_estimators=300, max_depth=4)
            m["iap"] = xgb.XGBRegressor(**p).fit(X[pay], np.log(iap[pay]))
            self.sigma_res[h] = float(np.std(np.log(iap[pay]) - m["iap"].predict(X[pay])))
            m["iaa"] = xgb.XGBRegressor(**_params(self.cfg, "reg:squarederror")).fit(X, iaa)
            self.models[h] = m
        return self

    def predict(self, df: pd.DataFrame, h: int) -> dict[str, np.ndarray]:
        X, m = self._X(df), self.models[h]
        p_pay = m["payer"].predict_proba(X)[:, 1]
        iap_cond = np.exp(np.clip(m["iap"].predict(X), 0, 8))
        iaa = np.clip(m["iaa"].predict(X), 0.0, None)
        total = np.clip(m["total"].predict(X), 0.0, None)
        # two-part composite P(pay) * E[spend | pay] + IAA (diagnostic; the ZILLN pseudo-labels use its components)
        cond_mean = np.exp(np.clip(m["iap"].predict(X) + 0.5 * self.sigma_res.get(h, 0.5) ** 2, 0, 8))
        composite = p_pay * cond_mean + iaa
        y_iap = np.where(p_pay > 0.5, iap_cond, 0.0)
        return {"total": total, "composite": composite, "p_pay": p_pay, "iap_cond": iap_cond, "y_iap": y_iap, "iaa": iaa}

    def save(self) -> None:
        d = out_dir("models")
        for h, m in self.models.items():
            for k, mod in m.items():
                mod.save_model(str(d / f"teacher_xgb_d{h}_{k}.json"))
        save_json({"categories": self.categories, "sigma_res": self.sigma_res}, d / "teacher_categories.json")


def fit_and_distill(df: pd.DataFrame, split: np.ndarray, cfg: dict) -> tuple[Teacher, dict, pd.DataFrame]:
    """Returns teacher, metrics, and a frame of pseudo-labels (one row per immature installer)."""
    t0 = time.time()
    inst = df["installed"].to_numpy() == 1
    mature = df["d30_matured"].to_numpy() == 1
    tr = df[inst & mature & (split != "test")]       # teacher fit on train+val matured installers
    te = df[inst & mature & (split == "test")]
    teacher = Teacher(cfg).fit(tr)
    metrics: dict = {"n_train_mature_installers": int(len(tr)), "n_test_mature_installers": int(len(te)), "device": xgb_device(cfg)}
    for h in (7, 30):
        pr = teacher.predict(te, h)
        y = te[f"ltv_d{h}"].to_numpy()
        yl = np.log1p(y)
        payer = (te[f"iap_d{h}"].to_numpy() > 0).astype(int)
        metrics[f"d{h}"] = {"r2_raw": float(r2_score(y, pr["total"])), "r2_raw_two_part": float(r2_score(y, pr["composite"])), "r2_log1p": float(r2_score(yl, np.log1p(pr["total"]))),
                            "mae": float(mean_absolute_error(y, pr["total"])),
                            "payer_auc": float(roc_auc_score(payer, pr["p_pay"])) if payer.min() != payer.max() else None}
    # LightGBM tabular baseline on the same features (D30 total) for comparison
    Xtr, Xte = teacher._X(tr), teacher._X(te)
    lg = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.04, num_leaves=31, subsample=0.85, colsample_bytree=0.85,
                           random_state=cfg["seed"], verbose=-1).fit(Xtr, tr["ltv_d30"])
    metrics["lightgbm_baseline_d30"] = {"r2_raw": float(r2_score(te["ltv_d30"], lg.predict(Xte)))}
    imp = pd.Series(teacher.models[30]["total"].get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    metrics["feature_importance_gain"] = (imp / imp.sum()).round(4).to_dict()
    metrics["meets_r2_target"] = bool(metrics["d30"]["r2_raw"] > cfg["teacher"]["min_r2"])
    # pseudo-labels for immature installers (all splits; student decides what to use)
    imm = df[inst & ~mature]
    ps = pd.DataFrame({"imp_id": imm["imp_id"].values})
    for h in (7, 30):
        pr = teacher.predict(imm, h)
        ps[f"pseudo_iap_d{h}"] = pr["y_iap"]
        ps[f"pseudo_iaa_d{h}"] = pr["iaa"]
        ps[f"pseudo_total_d{h}"] = pr["total"]
        ps[f"pseudo_ppay_d{h}"] = pr["p_pay"]
    metrics["n_pseudo_labelled"] = int(len(ps))
    metrics["pseudo_vs_truth_r2_d30"] = float(r2_score(imm["ltv_d30"], ps["pseudo_total_d30"]))   # diagnostic only
    metrics["fit_seconds"] = round(time.time() - t0, 1)
    teacher.save()
    ps.to_parquet(out_dir("data") / "pseudo_labels.parquet", index=False)
    save_json(metrics, out_dir("metrics") / "teacher_metrics.json")
    log.info("teacher D30 R2=%.3f (target>%.2f) D7 R2=%.3f | lgbm D30 R2=%.3f", metrics["d30"]["r2_raw"], cfg["teacher"]["min_r2"],
             metrics["d7"]["r2_raw"], metrics["lightgbm_baseline_d30"]["r2_raw"])
    return teacher, metrics, ps
