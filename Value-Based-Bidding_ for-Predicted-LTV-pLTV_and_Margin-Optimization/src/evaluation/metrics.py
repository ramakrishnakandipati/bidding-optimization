"""Evaluation metrics: AUROC, Brier, calibration drift, decile lift, Tweedie, net-margin ROAS sim."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score


def calibration_drift(pred, actual) -> float:
    """Sum(pred) / Sum(actual); 1.0 = perfectly calibrated in aggregate."""
    return float(np.sum(pred) / max(np.sum(actual), 1e-9))


def reliability_curve(y, p, n_bins=10) -> pd.DataFrame:
    q = pd.qcut(pd.Series(p), n_bins, duplicates="drop")
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p), "bin": q})
    g = d.groupby("bin", observed=True).agg(mean_pred=("p", "mean"), frac_pos=("y", "mean"), n=("y", "size"))
    return g.reset_index(drop=True)


def classification_metrics(y, p) -> dict:
    y = np.asarray(y)
    return {"auroc": float(roc_auc_score(y, p)), "brier": float(brier_score_loss(y, p)),
            "calibration_drift": calibration_drift(p, y), "base_rate": float(y.mean())}


def tweedie_dev_np(y, mu, p=1.5) -> np.ndarray:
    y, mu = np.maximum(np.asarray(y, float), 0), np.maximum(np.asarray(mu, float), 1e-6)
    return 2 * (y ** (2 - p) / ((1 - p) * (2 - p)) - y * mu ** (1 - p) / (1 - p) + mu ** (2 - p) / (2 - p))


def decile_lift(v_pred, v_actual, n=10) -> pd.DataFrame:
    d = pd.DataFrame({"pred": np.asarray(v_pred), "actual": np.asarray(v_actual)})
    d["decile"] = pd.qcut(d["pred"].rank(method="first"), n, labels=False) + 1
    g = d.groupby("decile").agg(mean_pred=("pred", "mean"), mean_actual=("actual", "mean"), n=("pred", "size")).reset_index()
    g["lift"] = g["mean_actual"] / d["actual"].mean()
    return g


def rank_quality(v_pred, v_actual) -> dict:
    from scipy.stats import spearmanr
    rho = spearmanr(v_pred, v_actual).statistic
    dl = decile_lift(v_pred, v_actual)
    return {"spearman": float(rho), "top_decile_lift": float(dl["lift"].iloc[-1]),
            "bottom_decile_lift": float(dl["lift"].iloc[0]),
            "mae": float(np.mean(np.abs(np.asarray(v_pred) - np.asarray(v_actual)))),
            "calibration_drift": calibration_drift(v_pred, v_actual)}


def simulate_bidding(df: pd.DataFrame, signal: np.ndarray, sim_cfg: dict, seed: int = 0) -> dict:
    """Stylised fixed-budget acquisition simulation.

    Every conversion i has a market cost c_i = coef * G_i^exp * lognormal noise (what the auction charges).
    A bidder ranks conversions by signal_i / c_i (value per cost, i.e. the tROAS rule) and buys in order
    until the budget (budget_fraction * total cost of all conversions) is exhausted.
    Realised outcome is the ground-truth net contribution margin.
    """
    rng = np.random.default_rng(seed)
    g = df["gross_value"].to_numpy()
    cost = sim_cfg["cost_coef"] * g ** sim_cfg["cost_exp"] * rng.lognormal(0, sim_cfg["cost_noise"], len(df))
    budget = sim_cfg["budget_fraction"] * cost.sum()
    order = np.argsort(-(np.asarray(signal) / cost))
    csum = np.cumsum(cost[order])
    sel = order[csum <= budget]
    sub = df.iloc[sel]
    c = cost[sel]
    v = sub["realized_total_net_margin"].to_numpy()
    wasted = (sub["is_cancelled"].to_numpy() == 1) | (v <= c)
    return {"n_acquired": int(len(sel)), "spend": float(c.sum()), "gross_revenue": float(sub["gross_value"].sum()),
            "net_margin": float(v.sum()), "net_profit": float(v.sum() - c.sum()),
            "gross_roas": float(sub["gross_value"].sum() / c.sum()), "net_margin_roas": float(v.sum() / c.sum()),
            "wasted_spend": float(c[wasted].sum()), "wasted_share": float(c[wasted].sum() / c.sum()),
            "cancel_rate": float(sub["is_cancelled"].mean()), "selected_idx": sel, "cost": cost}


def compare_bidding(df: pd.DataFrame, v_bid: np.ndarray, sim_cfg: dict, seed: int = 0) -> dict:
    """Gross-revenue bidding vs VBB, overall and per channel (same cost draw for fairness)."""
    gross = simulate_bidding(df, df["gross_value"].to_numpy(), sim_cfg, seed)
    vbb = simulate_bidding(df, np.asarray(v_bid), sim_cfg, seed)
    strip = lambda r: {k: v for k, v in r.items() if k not in ("selected_idx", "cost")}
    by_ch = {}
    for ch, sub in df.reset_index(drop=True).groupby("channel"):
        pos = sub.index.to_numpy()
        gs = simulate_bidding(sub, sub["gross_value"].to_numpy(), sim_cfg, seed)
        vs = simulate_bidding(sub, np.asarray(v_bid)[pos], sim_cfg, seed)
        by_ch[ch] = {"gross": strip(gs), "vbb": strip(vs)}
    up = vbb["net_profit"] - gross["net_profit"]
    return {"gross": strip(gross), "vbb": strip(vbb), "by_channel": by_ch,
            "net_profit_uplift": float(up), "net_profit_uplift_pct": float(up / abs(gross["net_profit"])) if gross["net_profit"] else None,
            "net_margin_uplift_pct": float(vbb["net_margin"] / gross["net_margin"] - 1)}
