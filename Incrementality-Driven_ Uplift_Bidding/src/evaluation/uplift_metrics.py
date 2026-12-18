"""Qini/AUUC/Uplift@K/ECE and counterfactual budget-constrained policy simulation."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from ..bidding import uplift_bidder as ub
from ..models.calibrator import empirical_uplift


def qini_curve(tau_hat, t, y):
    """Cumulative incremental conversions when targeting the top-k by tau_hat. Returns (frac, qini)."""
    order = np.argsort(-np.asarray(tau_hat), kind="stable")
    t, y = np.asarray(t)[order], np.asarray(y)[order]
    n = len(t)
    nt, nc = np.cumsum(t), np.cumsum(1 - t)
    yt, yc = np.cumsum(y * t), np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = np.where(nc > 0, yt - yc * nt / np.maximum(nc, 1), 0.0)
    frac = np.arange(1, n + 1) / n
    return np.concatenate([[0], frac]), np.concatenate([[0], gain])


def _trapz(y, x):
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def qini_coefficient(tau_hat, t, y):
    """Area between the Qini curve and the random-targeting line, normalised by population size."""
    x, q = qini_curve(tau_hat, t, y)
    n = len(t)
    return _trapz(q - x * q[-1], x) / n


def auuc(tau_hat, t, y):
    x, q = qini_curve(tau_hat, t, y)
    return _trapz(q, x) / len(t)


def uplift_at_k(tau_hat, t, y, k):
    order = np.argsort(-np.asarray(tau_hat), kind="stable")[: int(len(t) * k)]
    tt, yy = np.asarray(t)[order], np.asarray(y)[order]
    if (tt == 1).sum() == 0 or (tt == 0).sum() == 0:
        return 0.0
    return float(yy[tt == 1].mean() - yy[tt == 0].mean())


def decile_table(tau_pred, t, y, tau_true=None):
    """Deciles ordered by predicted uplift, decile 1 = highest."""
    order = np.argsort(-np.asarray(tau_pred), kind="stable")
    rows = []
    for d, idx in enumerate(np.array_split(order, 10), 1):
        tt, yy = np.asarray(t)[idx], np.asarray(y)[idx]
        obs = float(yy[tt == 1].mean() - yy[tt == 0].mean())
        r = {"decile": d, "n": int(len(idx)), "n_treated": int((tt == 1).sum()), "n_control": int((tt == 0).sum()),
             "predicted_uplift": float(np.asarray(tau_pred)[idx].mean()), "observed_uplift": obs,
             "abs_error": abs(float(np.asarray(tau_pred)[idx].mean()) - obs)}
        if tau_true is not None:
            r["true_uplift"] = float(np.asarray(tau_true)[idx].mean())
        rows.append(r)
    return pd.DataFrame(rows)


def ece(tau_pred, t, y):
    dt = decile_table(tau_pred, t, y)
    return float(np.average(dt.abs_error, weights=dt.n))


def evaluate_model(tau_raw, tau_cal, df):
    t, y = df.treatment.values, df.converted.values
    return {"qini_coefficient": qini_coefficient(tau_raw, t, y), "auuc": auuc(tau_raw, t, y),
            "uplift_at_10": uplift_at_k(tau_raw, t, y, .10), "uplift_at_20": uplift_at_k(tau_raw, t, y, .20),
            "uplift_at_40": uplift_at_k(tau_raw, t, y, .40),
            "ece_raw": ece(tau_raw, t, y), "ece_calibrated": ece(tau_cal, t, y),
            "corr_with_true_tau": float(np.corrcoef(tau_raw, df.tau_true.values)[0, 1])}


# ---------------------------------------------------------------- policy simulation
CLEARING_SIGMA = 0.15  # realised clearing price = predicted * lognormal(0, sigma)


def _policy_row_metrics(bid, df, b):
    """Expected per-impression outcomes of a bid vector (first-price auction, noisy clearing price)."""
    clearing = df.market_clearing_cpm.values
    with np.errstate(divide="ignore"):
        z = np.where(bid > 0, np.log(np.maximum(bid, 1e-9) / clearing) / CLEARING_SIGMA, -50.0)
    win = norm.cdf(z)
    spend = win * bid / 1000.0
    V = df.predicted_margin_rate.values * b["order_value"]
    inc_conv = win * df.tau_true.values / b["exposure_divisor"]
    return win, spend, inc_conv, inc_conv * V


def _summarise(name, bid, df, b, scale, budget, lam):
    win, spend, inc, inc_val = _policy_row_metrics(bid, df, b)
    S = spend.sum() * scale
    st = (df.quadrant == "SURE_THING").values
    sd = (df.quadrant == "SLEEPING_DOG").values
    ic = inc.sum() * scale
    return {"policy": name, "lambda": float(lam), "total_spend": float(S), "budget": float(budget), "budget_utilization_pct": float(100 * S / budget),
            "incremental_conversions": float(ic), "incremental_margin": float(inc_val.sum() * scale),
            "iROAS": float(inc_val.sum() * scale / S) if S > 0 else 0.0,
            "iCPA": float(S / ic) if ic > 0 else None,
            "pct_budget_wasted_on_sure_things": float(100 * spend[st].sum() / spend.sum()) if spend.sum() > 0 else 0.0,
            "pct_budget_on_sleeping_dogs": float(100 * spend[sd].sum() / spend.sum()) if spend.sum() > 0 else 0.0,
            "impressions_won": float(win.sum() * scale), "impressions_bid_on_pct": float(100 * (bid > 0).mean())}


def _solve_lambda(bid_fn, df, b, scale, budget, lo=0.05, hi=8.0):
    """Pick pacing lambda so that expected spend over the traffic matches the budget (bisection)."""
    def spend(l):
        return _policy_row_metrics(bid_fn(l), df, b)[1].sum() * scale
    if spend(hi) < budget:
        return hi
    if spend(lo) > budget:
        return lo
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if spend(mid) < budget else (lo, mid)
    return (lo + hi) / 2


def simulate_policies(df, pcvr, tau_raw, tau_cal, mu0, budget, bcfg, sure_threshold=None):
    """Equal-budget counterfactual replay of three bidders over the same (scaled) traffic.

    Incremental effects use the simulator ground truth tau_true; auctions are first-price with the
    realised clearing price drawn around market_clearing_cpm. Traffic volume is scaled so the Standard
    pCVR bidder at lambda=1 spends exactly `budget`; the other policies pace lambda to the same budget.
    """
    b = dict(bcfg)
    if sure_threshold is not None:
        b["p0_sure"] = float(sure_threshold)
    V = df.predicted_margin_rate.values * b["order_value"]
    clr = df.market_clearing_cpm.values
    std_fn = lambda l: ub.standard_pcvr_bids(pcvr, V, clr, l, b)
    raw_fn = lambda l: ub.raw_uplift_bids(tau_raw, V, clr, l, b)
    qa_fn = lambda l: ub.quadrant_aware_bids(mu0, tau_cal, V, clr, l, b)["shaded_cpm"]
    base_spend = _policy_row_metrics(std_fn(1.0), df, b)[1].sum()
    scale = budget / base_spend
    out = []
    for name, fn in [("Standard pCVR Bidder", std_fn), ("Raw Uplift Bidder", raw_fn),
                     ("Quadrant-Aware Calibrated Uplift Bidder", qa_fn)]:
        lam = 1.0 if name.startswith("Standard") else _solve_lambda(fn, df, b, scale, budget)
        out.append(_summarise(name, fn(lam), df, b, scale, budget, lam))
    std, qa = out[0], out[2]
    lift = {"iROAS_lift_pct": 100 * (qa["iROAS"] / std["iROAS"] - 1) if std["iROAS"] > 0 else None,
            "incremental_conversion_lift_pct": 100 * (qa["incremental_conversions"] / std["incremental_conversions"] - 1)
            if std["incremental_conversions"] > 0 else None,
            "sure_thing_spend_saved_usd": (std["pct_budget_wasted_on_sure_things"] * std["total_spend"]
                                           - qa["pct_budget_wasted_on_sure_things"] * qa["total_spend"]) / 100}
    return {"budget": budget, "p0_sure": b["p0_sure"], "policies": out, "summary": lift}
