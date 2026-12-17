"""Model metrics (AUC / LogLoss / calibration) and offline counterfactual auction replay.

Auction replay is an expected-value simulation: for each held-out auction the policy picks a SKU
and a bid; win/no-win is decided against the (ground-truth) first-price market clearing price and all
outcomes (clicks, revenue, return write-offs, contribution margin) use the latent true probabilities.
This is variance-free and unbiased for each policy.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, precision_recall_curve, roc_auc_score, roc_curve

from ..data.synthetic_generator import true_market_cpm, true_probabilities
from ..features.feature_engineering import build_matrix
from ..models.esmm_ple_ranker import predict_batched
from ..utils.gpu_utils import SEED, out_dir
from ..utils.logger import get_logger

log = get_logger("dpa.eval")
C_STD, C_PROFIT, C_ABL = "#7a7f87", "#0f8b6d", "#d98a1f"
plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


# ------------------------------------------------------------------------------ metrics
def ece(y, p, bins=10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def clf_metrics(y, p) -> dict:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {"auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "logloss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p)), "ece": ece(y, p),
            "base_rate": float(np.mean(y)), "n": int(len(y))}


def evaluate_models(test: pd.DataFrame, events_test: pd.DataFrame, preds: dict[str, dict]) -> dict:
    """preds: {model_name: {pctr, pctcvr, pret, margin}} aligned with ``test`` rows."""
    pur = test.purchase.values == 1
    metrics: dict = {}
    for name, p in preds.items():
        m = {"ctr": clf_metrics(test.click.values, p["pctr"]), "ctcvr": clf_metrics(test.purchase.values, p["pctcvr"])}
        m["return"] = clf_metrics(test.returned.values[pur], p["pret"][pur])
        err = p["margin"][pur] - test.basket_margin.values[pur]
        static_err = test.expected_basket_margin.values[pur] - test.basket_margin.values[pur]
        m["margin"] = {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
                       "static_formula_mae": float(np.abs(static_err).mean()), "n": int(pur.sum())}
        # agreement with latent ground truth (available only because data is synthetic)
        m["vs_truth"] = {
            "corr_ctr": float(np.corrcoef(p["pctr"], events_test.true_ctr.values)[0, 1]),
            "corr_ctcvr": float(np.corrcoef(p["pctcvr"], events_test.true_ctcvr.values)[0, 1]),
            "corr_exp_margin": float(np.corrcoef(p["margin"], events_test.true_exp_margin.values)[0, 1]),
        }
        metrics[name] = m
    with open(out_dir("metrics") / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    pd.DataFrame([{"model": n, "task": t, **{k: v for k, v in d.items() if isinstance(v, (int, float))}}
                  for n, m in metrics.items() for t, d in m.items()]).to_csv(out_dir("metrics") / "model_metrics.csv", index=False)
    return metrics


# ------------------------------------------------------------------------------ plots: models
def plot_model_curves(test: pd.DataFrame, preds: dict[str, dict], esmm_hist: dict | None) -> list[str]:
    d = out_dir("plots")
    pur = test.purchase.values == 1
    tasks = [("pCTR (click)", test.click.values, "pctr", None), ("pCTCVR (purchase)", test.purchase.values, "pctcvr", None),
             ("pReturn | purchase", test.returned.values[pur], "pret", pur)]
    colors = {"ESMM-PLE (CUDA)": C_PROFIT, "XGBoost (GPU)": C_ABL}
    files = []
    for kind in ["roc", "pr", "calibration"]:
        fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
        for a, (title, y, key, mask) in zip(ax, tasks):
            for n, p in preds.items():
                s = p[key] if mask is None else p[key][mask]
                c = colors.get(n, C_STD)
                if kind == "roc":
                    fpr, tpr, _ = roc_curve(y, s)
                    a.plot(fpr, tpr, color=c, label=f"{n} AUC={roc_auc_score(y, s):.3f}")
                elif kind == "pr":
                    pr, rc, _ = precision_recall_curve(y, s)
                    a.plot(rc, pr, color=c, label=f"{n} AP={average_precision_score(y, s):.3f}")
                else:
                    fo, mp = calibration_curve(y, np.clip(s, 0, 1), n_bins=10, strategy="quantile")
                    a.plot(mp, fo, "o-", color=c, ms=4, label=f"{n} ECE={ece(y, s):.4f}")
            if kind == "roc":
                a.plot([0, 1], [0, 1], "--", color="#bbb")
                a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate")
            elif kind == "pr":
                a.set_xlabel("Recall"); a.set_ylabel("Precision")
            else:
                hi = max(a.get_xlim()[1], a.get_ylim()[1])
                a.plot([0, hi], [0, hi], "--", color="#bbb")
                a.set_xlabel("Mean predicted probability"); a.set_ylabel("Observed frequency")
            a.set_title(title)
            a.legend(fontsize=8)
        fig.suptitle({"roc": "ROC curves", "pr": "Precision-Recall curves", "calibration": "Calibration (quantile bins)"}[kind])
        fig.tight_layout()
        fn = d / ({"roc": "roc_curves.png", "pr": "pr_curves.png", "calibration": "calibration_curves.png"}[kind])
        fig.savefig(fn, bbox_inches="tight")
        plt.close(fig)
        files.append(str(fn))
    if esmm_hist:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ep = np.arange(1, len(esmm_hist["train_total"]) + 1)
        ax[0].plot(ep, esmm_hist["train_total"], color=C_PROFIT, label="train")
        ax[0].plot(ep, esmm_hist["val_total"], color=C_ABL, label="validation")
        ax[0].set_title("ESMM-PLE total weighted loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
        for t, c in zip(["ctr", "ctcvr", "ret", "margin"], [C_PROFIT, "#2a6fb0", C_ABL, "#a23b72"]):
            ax[1].plot(ep, [v[t] for v in esmm_hist["val"]], color=c, label=f"val {t}")
        ax[1].set_title("Per-task validation loss"); ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=8)
        fig.tight_layout()
        fn = d / "esmm_loss_curves.png"
        fig.savefig(fn, bbox_inches="tight")
        plt.close(fig)
        files.append(str(fn))
    return files


def plot_bid_shading(shader, device) -> str:
    """Win-rate curve W(b), expected surplus and the optimal shaded bid for three value levels."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    floor, exch = 8.0, 0
    price = 120.0
    for rev, c in zip([400.0, 1200.0, 3000.0], ["#2a6fb0", C_PROFIT, "#a23b72"]):
        max_cpm = rev * 0.18
        pc = rev / 1000.0 / price
        grid = np.linspace(floor, max_cpm, 300)
        w = shader.win_prob(grid, np.full_like(grid, exch), np.full_like(grid, pc), np.full_like(grid, price), np.full_like(grid, floor))
        ax[0].plot(grid, w, color=c, label=f"revenue CPM={rev:.0f}")
        surplus = (max_cpm * 3.0 - grid) * w
        ax[1].plot(grid, surplus, color=c)
        b, wb, s = shader.shade(np.array([max_cpm]), np.array([max_cpm * 3.0]), np.array([floor]), np.array([exch]), np.array([pc]), np.array([price]), device)
        ax[1].scatter([b[0]], [s[0]], color=c, zorder=5)
        ax[1].axvline(max_cpm, color=c, ls=":", lw=1)
        ax[1].annotate(f"bid {b[0]:.0f}\nmax {max_cpm:.0f}", (b[0], s[0]), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax[0].set_title("Exchange win-rate curve W(b) = P(market price <= b)"); ax[0].set_xlabel("bid CPM"); ax[0].set_ylabel("win probability")
    ax[0].legend(fontsize=8)
    ax[1].set_title("Expected surplus (ProfitCPM - b) * W(b); dot = shaded optimum; dotted = POAS ceiling")
    ax[1].set_xlabel("bid CPM"); ax[1].set_ylabel("expected surplus per 1000 imps")
    fig.tight_layout()
    fn = out_dir("plots") / "bid_shading_curves.png"
    fig.savefig(fn, bbox_inches="tight")
    plt.close(fig)
    return str(fn)


# ------------------------------------------------------------------------------ auction replay
class ReplayContext:
    def __init__(self, cfg, device, users, skus, events, retriever, esmm, scaler, shader, shifts):
        self.cfg, self.device = cfg, device
        self.users_i = users.set_index("user_id", drop=False)
        self.skus_i = skus.set_index("sku_id", drop=False)
        self.users, self.skus, self.events = users, skus, events
        self.retriever, self.esmm, self.scaler, self.shader, self.shifts = retriever, esmm, scaler, shader, shifts


def _candidates(ctx: ReplayContext, auctions: pd.DataFrame, mode, k: int) -> pd.DataFrame:
    users = ctx.users_i.loc[auctions.user_id.values].reset_index(drop=True)
    idx, _ = ctx.retriever.retrieve(users, k=k, apply_filters=mode)
    idx = idx.cpu().numpy()
    sku_ids = ctx.retriever.sku_ids[idx]                                   # A, K
    rep = lambda a: np.repeat(a, k)
    return pd.DataFrame({
        "auction": rep(np.arange(len(auctions))), "user_id": rep(auctions.user_id.values), "sku_id": sku_ids.reshape(-1),
        "device": rep(auctions.device.values), "exchange": rep(auctions.exchange.values), "floor_cpm": rep(auctions.floor_cpm.values),
        "recency_days": rep(auctions.recency_days.values), "frequency_7d": rep(auctions.frequency_7d.values),
        "cart_abandons_30d": rep(auctions.cart_abandons_30d.values), "hour": rep(auctions.hour.values), "dow": rep(auctions.dow.values)})


def _score(ctx: ReplayContext, cand: pd.DataFrame) -> pd.DataFrame:
    X = build_matrix(cand, ctx.users_i, ctx.skus_i)
    p = predict_batched(ctx.esmm, ctx.scaler.transform(X), ctx.device)
    cand = cand.copy()
    for k, v in p.items():
        cand[k] = v
    cand["price"] = ctx.skus_i.retail_price.loc[cand.sku_id.values].values
    return cand


def _pick(cand: pd.DataFrame, score: np.ndarray, k: int) -> pd.DataFrame:
    s = score.reshape(-1, k)
    best = s.argmax(axis=1) + np.arange(len(s)) * k
    return cand.iloc[best].reset_index(drop=True)


def _outcomes(ctx: ReplayContext, ch: pd.DataFrame, bid: np.ndarray, noise: np.ndarray) -> pd.DataFrame:
    t_ctr, t_cvr, t_ret, t_margin = true_probabilities(
        ctx.users, ctx.skus, ch.user_id.values, ch.sku_id.values, ch.device.values, ch.recency_days.values,
        ch.frequency_7d.values, ch.cart_abandons_30d.values, ctx.shifts)
    price = ch.price.values
    market = true_market_cpm(t_ctr * t_cvr, price, ch.exchange.values, ch.floor_cpm.values, noise)
    bid_ok = (bid >= ch.floor_cpm.values) & (bid > 0)
    win = bid_ok & (bid >= market)
    w = win.astype(float)
    t_ctcvr = t_ctr * t_cvr
    df = pd.DataFrame({
        "sku_id": ch.sku_id.values, "bid_cpm": bid, "bid": bid_ok.astype(int), "win": w,
        "spend": w * bid / 1000.0, "clicks": w * t_ctr, "purchases": w * t_ctcvr,
        "revenue": w * t_ctcvr * price, "return_losses": w * t_ctcvr * t_ret * price,
        "contribution_margin": w * t_ctcvr * t_margin})
    df["net_profit"] = df.contribution_margin - df.spend
    return df


def run_auction_simulation(ctx: ReplayContext, target_poas: float | None = None, n_auctions: int | None = None) -> dict:
    cfg = ctx.cfg
    target_poas = target_poas or cfg["business"]["target_poas"]
    roas_t = cfg["business"]["roas_target"]
    n = n_auctions or cfg["evaluation"]["sim_auctions"]
    k = cfg["evaluation"]["sim_candidates_per_auction"]
    rng = np.random.default_rng(SEED)
    test = ctx.events[ctx.events.split == "test"]
    auctions = test.sample(n=min(n, len(test)), random_state=SEED).sort_values("event_id").reset_index(drop=True)
    noise = rng.lognormal(0.0, 0.30, len(auctions))                 # shared market noise (common random numbers)

    # Policy A: standard DPA -- stock filter only, rank by pCTCVR * price, value bid = revenue CPM / ROAS target
    cand_a = _score(ctx, _candidates(ctx, auctions, "stock", k))
    ch_a = _pick(cand_a, (cand_a.pctcvr * cand_a.price).values, k)
    rev_a = 1000.0 * ch_a.pctcvr.values * ch_a.price.values
    bid_a = ctx.shader.standard_bid(rev_a, roas_t)
    # Policy B: margin-aware -- stock + margin floor, rank by pCTCVR * net basket margin, POAS max-CPM + shading
    cand_b = _score(ctx, _candidates(ctx, auctions, "full", k))
    ep_b = (cand_b.pctcvr * cand_b.margin).values
    ch_b = _pick(cand_b, ep_b, k)
    ep_ch = ch_b.pctcvr.values * ch_b.margin.values
    rev_b = 1000.0 * ch_b.pctcvr.values * ch_b.price.values
    maxcpm = np.where(ep_ch > cfg["bidding"]["min_expected_profit"], ep_ch * 1000.0 / target_poas, 0.0)
    shaded, winp, surplus = ctx.shader.shade(maxcpm, ep_ch * 1000.0, ch_b.floor_cpm.values, ch_b.exchange.values, ch_b.pctcvr.values, ch_b.price.values, ctx.device)
    bid_b = np.where(surplus > 0, shaded, 0.0)
    bid_c = np.where(maxcpm > ch_b.floor_cpm.values, np.minimum(maxcpm, ctx.shader.cap), 0.0)   # ablation: no shading

    res = {"A_standard_roas": _outcomes(ctx, ch_a, bid_a, noise), "B_profit_aware": _outcomes(ctx, ch_b, bid_b, noise),
           "C_margin_rank_no_shading": _outcomes(ctx, ch_b, bid_c, noise)}
    summary = {}
    for name, df in res.items():
        s = df[["spend", "revenue", "return_losses", "contribution_margin", "net_profit", "clicks", "purchases", "win", "bid"]].sum()
        summary[name] = {
            "auctions": int(len(df)), "bids_placed": int(s.bid), "wins": float(s.win), "win_rate_of_bids": float(s.win / max(s.bid, 1)),
            "ad_spend": float(s.spend), "gross_revenue": float(s.revenue), "return_write_offs": float(s.return_losses),
            "contribution_margin": float(s.contribution_margin), "net_profit": float(s.net_profit),
            "expected_clicks": float(s.clicks), "expected_purchases": float(s.purchases),
            "ROAS": float(s.revenue / max(s.spend, 1e-9)), "POAS": float(s.contribution_margin / max(s.spend, 1e-9)),
            "avg_paid_cpm": float(s.spend * 1000 / max(s.win, 1e-9)),
            "avg_item_net_margin_pct": float(s.contribution_margin / max(s.revenue, 1e-9))}
    a, b = summary["A_standard_roas"], summary["B_profit_aware"]
    summary["lift_B_vs_A"] = {
        "net_profit_delta": b["net_profit"] - a["net_profit"],
        "net_profit_lift_pct": float((b["net_profit"] - a["net_profit"]) / max(abs(a["net_profit"]), 1e-9) * 100),
        "poas_delta": b["POAS"] - a["POAS"], "ad_spend_change_pct": float((b["ad_spend"] / max(a["ad_spend"], 1e-9) - 1) * 100),
        "return_writeoff_change_pct": float((b["return_write_offs"] / max(a["return_write_offs"], 1e-9) - 1) * 100)}
    # bootstrap CI over auctions for net-profit difference
    diff = (res["B_profit_aware"].net_profit - res["A_standard_roas"].net_profit).values
    bs = [diff[rng.integers(0, len(diff), len(diff))].sum() for _ in range(300)]
    summary["lift_B_vs_A"]["net_profit_delta_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    summary["config"] = {"target_poas": target_poas, "roas_target": roas_t, "n_auctions": int(len(auctions)), "candidates_per_auction": k,
                         "method": "expected-value counterfactual replay on time-held-out auctions"}
    mix = {}
    for name, ch in [("A_standard_roas", ch_a), ("B_profit_aware", ch_b)]:
        arche = ctx.skus_i.archetype.loc[ch.sku_id.values].values
        d = res[name]
        mix[name] = {a_: float((d.win.values[arche == a_]).sum()) for a_ in np.unique(arche)}
    summary["won_impressions_by_archetype"] = mix

    with open(out_dir("metrics") / "auction_simulation.json", "w") as f:
        json.dump(summary, f, indent=2)
    rows = []
    for name, df in res.items():
        df = df.copy()
        df.insert(0, "policy", name)
        df.insert(1, "auction", np.arange(len(df)))
        rows.append(df)
    long = pd.concat(rows, ignore_index=True)
    long["archetype"] = ctx.skus_i.archetype.loc[long.sku_id.values].values
    long.to_csv(out_dir("metrics") / "auction_simulation.csv", index=False)
    plot_profit_vs_roas(res)
    log.info("auction replay: A net=%.1f POAS=%.2f | B net=%.1f POAS=%.2f", a["net_profit"], a["POAS"], b["net_profit"], b["POAS"])
    return {"summary": summary, "per_auction": res}


def plot_profit_vs_roas(res: dict[str, pd.DataFrame]) -> str:
    style = {"A_standard_roas": ("Policy A: Standard ROAS DPA", C_STD, "-"), "B_profit_aware": ("Policy B: Margin-aware + shading", C_PROFIT, "-"),
             "C_margin_rank_no_shading": ("Ablation: margin ranking, no shading", C_ABL, "--")}
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for name, df in res.items():
        lab, c, ls = style[name]
        x = np.arange(len(df))
        for a, col, t in zip(ax.ravel(), ["net_profit", "spend", "return_losses"], ["Cumulative net profit ($)", "Cumulative ad spend ($)", "Cumulative return write-offs ($)"]):
            a.plot(x, df[col].cumsum(), color=c, ls=ls, label=lab)
            a.set_title(t); a.set_xlabel("auction #")
        cs, cm = df.spend.cumsum().values, df.contribution_margin.cumsum().values
        ax[1, 1].plot(x[200:], cm[200:] / np.maximum(cs[200:], 1e-9), color=c, ls=ls, label=lab)
    ax[1, 1].set_title("Cumulative POAS (contribution margin / ad spend)"); ax[1, 1].set_xlabel("auction #")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle("Counterfactual auction replay: Standard ROAS DPA vs Margin-aware DPA", fontsize=13)
    fig.tight_layout()
    fn = out_dir("plots") / "profit_vs_roas_comparison.png"
    fig.savefig(fn, bbox_inches="tight")
    plt.close(fig)
    return str(fn)


def simulate_budget(per_auction: dict[str, pd.DataFrame], budget: float, seed: int = SEED) -> dict:
    """Scale the replay to a total ad budget by bootstrap-resampling auctions until spend reaches ``budget``."""
    out = {}
    for name in ["A_standard_roas", "B_profit_aware"]:
        df = per_auction[name]
        rng = np.random.default_rng(seed)
        mean_spend = max(df.spend.mean(), 1e-9)
        n_need = int(budget / mean_spend * 1.15) + 100
        draw = df.iloc[rng.integers(0, len(df), n_need)]
        cs = draw.spend.cumsum().values
        cut = int(np.searchsorted(cs, budget, side="right"))
        d = draw.iloc[:cut]
        s = d[["spend", "revenue", "return_losses", "contribution_margin", "net_profit", "purchases", "win"]].sum()
        out[name] = {"ad_spend": float(s.spend), "gross_revenue": float(s.revenue), "return_write_offs": float(s.return_losses),
                     "contribution_margin": float(s.contribution_margin), "net_profit": float(s.net_profit),
                     "purchases": float(s.purchases), "auctions_consumed": int(cut),
                     "POAS": float(s.contribution_margin / max(s.spend, 1e-9)), "ROAS": float(s.revenue / max(s.spend, 1e-9))}
    return out
