"""Baseline pCVR / organic mu0 models, CATE isotonic calibrator and CACE win-rate adjustment."""
import json
import numpy as np
import joblib
from pathlib import Path
from sklearn.isotonic import IsotonicRegression
from .meta_learners import make_clf


class BaselineModels:
    """pCVR: P(Y=1|X, T=1) (what a standard bidder uses). Organic: mu0 = P(Y=1|X, T=0) from ghost-ad holdout."""

    def __init__(self, cfg, features):
        self.cfg, self.features = cfg, features

    def fit(self, train):
        X, T, Y = train[self.features].values, train.treatment.values, train.converted.values
        self.pcvr = make_clf(self.cfg, 11).fit(X[T == 1], Y[T == 1])
        self.organic = make_clf(self.cfg, 12).fit(X[T == 0], Y[T == 0])
        return self

    def predict_pcvr(self, df):
        return self.pcvr.predict_proba(df[self.features].values)[:, 1]

    def predict_organic(self, df):
        return self.organic.predict_proba(df[self.features].values)[:, 1]

    def save(self, d):
        p = Path(d) / "baseline_organic_pcvr.joblib"
        joblib.dump(self, p)
        return [str(p)]


def empirical_uplift(tau_hat, t, y, bins):
    """Per-bin (quantile) mean predicted tau and observed uplift (Y|T=1 - Y|T=0)."""
    order = np.argsort(tau_hat)
    rows = []
    for idx in np.array_split(order, bins):
        tt, yy = t[idx], y[idx]
        if (tt == 1).sum() == 0 or (tt == 0).sum() == 0:
            continue
        rows.append({"pred": float(tau_hat[idx].mean()),
                     "obs": float(yy[tt == 1].mean() - yy[tt == 0].mean()),
                     "n": int(len(idx)), "n_control": int((tt == 0).sum())})
    return rows


class CATECalibrator:
    """Isotonic mapping tau_hat -> observed uplift fit on validation quantile bins, + CACE adjustment."""

    def __init__(self, n_bins=20, assumed_win_rate=1.0):
        self.n_bins, self.win_rate = n_bins, assumed_win_rate
        self.iso = IsotonicRegression(increasing=True, out_of_bounds="clip")

    def fit(self, tau_hat, t, y):
        rows = empirical_uplift(np.asarray(tau_hat), np.asarray(t), np.asarray(y), self.n_bins)
        x = np.array([r["pred"] for r in rows]); o = np.array([r["obs"] for r in rows])
        w = np.array([r["n_control"] for r in rows], float)
        self.iso.fit(x, o, sample_weight=w)
        self.bin_table = rows
        return self

    def transform(self, tau_hat, win_rate=None):
        """Calibrated ITT uplift; divide by win rate for per-exposed (CACE) effect."""
        tau = self.iso.predict(np.atleast_1d(np.asarray(tau_hat, float)))
        return self.cace(tau, win_rate)

    def cace(self, tau, win_rate=None):
        wr = float(np.clip(win_rate if win_rate is not None else self.win_rate, 0.2, 1.0))
        return tau / wr

    def save(self, d):
        p = Path(d) / "calibrator.joblib"
        joblib.dump(self, p)
        return [str(p)]
