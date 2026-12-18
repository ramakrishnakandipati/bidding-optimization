"""GPU (CUDA XGBoost) X-Learner (EconML) and cross-fitted Doubly-Robust learner."""
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import KFold
from xgboost import XGBClassifier, XGBRegressor

from ..utils.device import xgb_device


def _xgb_params(cfg, seed):
    x = cfg["xgb"]
    return dict(n_estimators=x["n_estimators"], max_depth=x["max_depth"], learning_rate=x["learning_rate"],
                subsample=x["subsample"], colsample_bytree=x["colsample_bytree"],
                tree_method="hist", device=xgb_device(), random_state=seed, n_jobs=4)


def make_clf(cfg, seed=0):
    return XGBClassifier(**_xgb_params(cfg, seed), eval_metric="logloss")


def make_reg(cfg, seed=0, **over):
    return XGBRegressor(**{**_xgb_params(cfg, seed), **over})


def make_prob_reg(cfg, seed=0):
    """Regressor returning probabilities from predict() (EconML calls predict on outcome models)."""
    return XGBRegressor(**_xgb_params(cfg, seed), objective="binary:logistic")


class XLearnerCUDA:
    name = "x_learner"

    def __init__(self, cfg, features):
        self.cfg, self.features = cfg, features
        self.model = None

    def fit(self, df):
        from econml.metalearners import XLearner
        X, T, Y = df[self.features].values, df["treatment"].values, df["converted"].values
        seed = self.cfg["seed"]
        # outcome models: logistic-objective regressors (predict() -> probability); CATE models: regressors on imputed effects
        self.model = XLearner(models=make_prob_reg(self.cfg, seed), cate_models=make_reg(self.cfg, seed + 1),
                              propensity_model=make_clf(self.cfg, seed + 2))
        self.model.fit(Y, T, X=X)
        return self

    def predict_tau(self, df):
        return np.asarray(self.model.effect(df[self.features].values)).ravel()

    def save(self, d):
        d = Path(d)
        joblib.dump(self, d / "x_learner_cuda.joblib")
        # XGBoost JSON boosters for the final CATE regressors
        paths = []
        try:
            for i, m in enumerate(self.model.cate_models):
                p = d / f"x_learner_cate_model_{i}.json"
                m.save_model(p); paths.append(str(p))
        except Exception:
            pass
        return [str(d / "x_learner_cuda.joblib")] + paths


class DRLearnerCUDA:
    """Cross-fitted AIPW pseudo-outcome learner with CUDA XGBoost nuisances."""
    name = "dr_learner"

    def __init__(self, cfg, features, n_folds=3):
        self.cfg, self.features, self.n_folds = cfg, features, n_folds
        self.final = None

    def fit(self, df):
        X, T, Y = df[self.features].values, df["treatment"].values, df["converted"].values
        seed = self.cfg["seed"]
        n = len(df)
        mu0, mu1, e = np.zeros(n), np.zeros(n), np.zeros(n)
        for k, (tr, te) in enumerate(KFold(self.n_folds, shuffle=True, random_state=seed).split(X)):
            m0 = make_clf(self.cfg, seed + k).fit(X[tr][T[tr] == 0], Y[tr][T[tr] == 0])
            m1 = make_clf(self.cfg, seed + k).fit(X[tr][T[tr] == 1], Y[tr][T[tr] == 1])
            pr = make_clf(self.cfg, seed + k).fit(X[tr], T[tr])
            mu0[te], mu1[te] = m0.predict_proba(X[te])[:, 1], m1.predict_proba(X[te])[:, 1]
            e[te] = pr.predict_proba(X[te])[:, 1]
        e = np.clip(e, 0.05, 0.95)
        pseudo = mu1 - mu0 + T * (Y - mu1) / e - (1 - T) * (Y - mu0) / (1 - e)
        # shallow, strongly regularised final stage: AIPW pseudo-outcomes are very noisy
        self.final = make_reg(self.cfg, seed + 99, n_estimators=200, max_depth=3, learning_rate=0.03,
                              min_child_weight=200).fit(X, pseudo)
        return self

    def predict_tau(self, df):
        return self.final.predict(df[self.features].values)

    def save(self, d):
        d = Path(d)
        self.final.save_model(d / "dr_learner_final.json")
        joblib.dump(self, d / "dr_learner_cuda.joblib")
        return [str(d / "dr_learner_cuda.joblib"), str(d / "dr_learner_final.json")]
