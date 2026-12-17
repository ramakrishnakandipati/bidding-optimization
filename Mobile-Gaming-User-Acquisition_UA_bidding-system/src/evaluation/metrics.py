"""AdTech + LTV metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, r2_score, roc_auc_score


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def pr_auc(y, p):
    return float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def logloss(y, p):
    return float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]))


def normalized_entropy(y, p):
    """Facebook NE: logloss / entropy of the base rate (lower is better; <1 beats the constant predictor)."""
    ctr = float(np.clip(np.mean(y), 1e-7, 1 - 1e-7))
    return logloss(y, p) / float(-(ctr * np.log(ctr) + (1 - ctr) * np.log(1 - ctr)))


def gini(y_true, y_score) -> float:
    """Normalised Gini of a score against a non-negative target (2*AUC-like area for continuous LTV)."""
    y_true, y_score = np.asarray(y_true, float), np.asarray(y_score, float)

    def raw(yt, ys):
        o = np.argsort(-ys, kind="mergesort")
        cum = np.cumsum(yt[o]) / max(yt.sum(), 1e-12)
        return cum.sum() / len(yt) - (len(yt) + 1) / (2 * len(yt))

    return float(raw(y_true, y_score) / max(raw(y_true, y_true), 1e-12))


def decile_lift(y_true, y_score, n: int = 10) -> list[dict]:
    """Rows sorted by score descending; lift = decile mean / overall mean; also revenue capture share."""
    y_true, y_score = np.asarray(y_true, float), np.asarray(y_score, float)
    o = np.argsort(-y_score, kind="mergesort")
    parts = np.array_split(y_true[o], n)
    mean, tot = y_true.mean(), y_true.sum()
    rows, cum = [], 0.0
    for i, p in enumerate(parts):
        cum += p.sum()
        rows.append({"decile": i + 1, "mean_ltv": float(p.mean()), "lift": float(p.mean() / max(mean, 1e-12)),
                     "share_of_revenue": float(p.sum() / max(tot, 1e-12)), "cum_share": float(cum / max(tot, 1e-12))})
    return rows


def wape(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / max(np.abs(y).sum(), 1e-12))


def r2(y, p) -> float:
    return float(r2_score(y, p))


def reliability(y, p, bins: int = 15):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    xs, ys, ns = [], [], []
    for b in range(bins):
        m = idx == b
        if m.any():
            xs.append(float(p[m].mean())); ys.append(float(y[m].mean())); ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def zilln_nll_np(p_pay, mu, sigma, y) -> float:
    """Mean ZILLN NLL (numpy) for evaluation."""
    y = np.asarray(y, float)
    p = np.clip(p_pay, 1e-7, 1 - 1e-7)
    ly = np.log(np.clip(y, 1e-6, None))
    pos = np.log(p) - ly - np.log(sigma) - 0.5 * np.log(2 * np.pi) - 0.5 * ((ly - mu) / sigma) ** 2
    return float(-np.where(y > 0, pos, np.log(1 - p)).mean())
