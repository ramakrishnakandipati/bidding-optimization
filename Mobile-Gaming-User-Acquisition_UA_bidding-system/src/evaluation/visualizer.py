"""300-DPI diagnostic + business plots -> output/plots/."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from ..utils.device import out_dir
from ..utils.logger import get_logger
from . import metrics as M

log = get_logger("ua.viz")
DPI = 300
C = {"blue": "#2a6fdb", "orange": "#e8833a", "green": "#2e9e6b", "red": "#d1495b", "purple": "#7a5cc7", "grey": "#7f8793", "gold": "#d9a520"}
STRAT_COL = {"naive_cpi": C["grey"], "unshaded_value": C["orange"], "shaded_unpaced": C["purple"], "shaded_pid": C["green"]}
STRAT_LBL = {"naive_cpi": "Static CPI bidding", "unshaded_value": "Unshaded pIPM x pLTV", "shaded_unpaced": "Shaded (no pacing)", "shaded_pid": "Shaded + PID pacing"}


def _style():
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100, "savefig.dpi": DPI, "font.size": 10})


def _save(fig, name: str) -> str:
    p = out_dir("plots") / name
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(p)


def plot_ltv_heavy_tail(df) -> str:
    i = df[df.installed == 1]
    y = i.ltv_d30.to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].hist(np.log10(y), bins=70, color=C["blue"], alpha=0.85)
    ax[0].set_xlabel("log10 D30 LTV ($)"); ax[0].set_ylabel("installers"); ax[0].set_yscale("log")
    ax[0].set_title("Zero-inflated heavy-tailed D30 LTV (IAA mass + payer tail)")
    ys = np.sort(y)[::-1]
    ax[1].loglog(ys, np.arange(1, len(ys) + 1) / len(ys), color=C["red"], lw=2)
    ax[1].set_xlabel("D30 LTV ($)"); ax[1].set_ylabel("P(LTV >= x)"); ax[1].set_title("CCDF: whales (>=$100) vs minnows vs IAA-only")
    share = ys[ys >= 100].sum() / ys.sum()
    ax[1].text(0.04, 0.08, f"whales: {np.mean(y >= 100):.1%} of installers\n= {share:.0%} of D30 revenue", transform=ax[1].transAxes, bbox=dict(fc="white", ec=C["grey"]))
    return _save(fig, "ltv_heavy_tail_distribution.png")


def plot_calibration(ctx) -> str:
    t, pt, cal = ctx["test_df"], ctx["pt"], ctx["cal_t"]
    y = t.installed.to_numpy()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for p, lab, col in ((pt["pipm"], "raw ESMM", C["orange"]), (cal, "isotonic calibrated", C["green"])):
        x, yy, _ = M.reliability(y, p, 12)
        ax[0].plot(x, yy, "o-", label=f"{lab} (ECE {ctx['ev']['pipm_raw' if 'raw' in lab else 'pipm_calibrated']['ece']:.4f})", color=col)
    mx = max(pt["pipm"].max(), 0.2)
    ax[0].plot([0, mx], [0, mx], "--", color=C["grey"]); ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_title("pIPM reliability (test)"); ax[0].set_xlabel("predicted"); ax[0].set_ylabel("observed install rate"); ax[0].legend()
    m = ctx["mature_t"]
    pay = (t.iap_d30.to_numpy()[m] > 0).astype(int)
    x, yy, _ = M.reliability(pay, pt["p_pay30"][m], 8)
    ax[1].plot(x, yy, "o-", color=C["blue"]); ax[1].plot([0, 1], [0, 1], "--", color=C["grey"])
    ax[1].set_title("ZILLN payer-probability reliability (D30)"); ax[1].set_xlabel("predicted p_pay"); ax[1].set_ylabel("observed payer rate")
    s = ctx["ev"]["shader"]
    tdev = ctx["engine"].device
    from ..data.features import FeatureEncoder  # noqa: F401
    v = ctx["engine"].valuate_df(t)   # shader mu/sigma
    from ..models.bid_shader import lognormal_cdf
    bids = torch.as_tensor(t.logged_bid_ecpm.to_numpy(np.float32), device=tdev)
    pw = lognormal_cdf(bids, v["clr_mu"], v["clr_sigma"]).cpu().numpy()
    x, yy, _ = M.reliability(t.won.to_numpy(), pw, 12)
    ax[2].plot(x, yy, "o-", color=C["purple"]); ax[2].plot([0, 1], [0, 1], "--", color=C["grey"])
    ax[2].set_title(f"Censored shader: P(win) reliability (AUC {s['win_auc']:.3f})"); ax[2].set_xlabel("predicted F(b|x)"); ax[2].set_ylabel("observed win rate")
    return _save(fig, "calibration_reliability_curves.png")


def plot_decile_lift(ctx) -> str:
    t, pt = ctx["test_df"], ctx["pt"]
    m = ctx["mature_t"] | ctx["recent_t"]
    y, p = t.ltv_d30.to_numpy()[m], pt["pltv30"][m]
    dl = M.decile_lift(y, p)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4))
    ax[0].bar([d["decile"] for d in dl], [d["lift"] for d in dl], color=C["blue"])
    ax[0].axhline(1, color=C["grey"], ls="--"); ax[0].set_xlabel("pLTV decile (1 = highest predicted)"); ax[0].set_ylabel("lift vs mean D30 LTV")
    ax[0].set_title(f"pLTV decile lift (top decile {dl[0]['lift']:.1f}x)")
    cum = [0] + [d["cum_share"] for d in dl]
    o = np.argsort(-y); oracle = np.concatenate([[0], np.cumsum([x.sum() for x in np.array_split(y[o], 10)]) / y.sum()])
    xs = np.linspace(0, 1, 11)
    ax[1].plot(xs, cum, "o-", color=C["green"], label=f"pLTV model (Gini {M.gini(y, p):.2f})")
    ax[1].plot(xs, oracle, "--", color=C["gold"], label="oracle"); ax[1].plot(xs, xs, ":", color=C["grey"], label="random")
    ax[1].set_xlabel("fraction of installers (ranked by pLTV)"); ax[1].set_ylabel("cumulative share of D30 revenue"); ax[1].legend(); ax[1].set_title("Cumulative revenue gain curve")
    return _save(fig, "pltv_decile_lift.png")


def plot_surplus_curves(ctx) -> str:
    eng, t = ctx["engine"], ctx["test_df"]
    segs = [("Flagship GPU", "4X Strategy", "Playable"), ("Mid-Range", "RPG", "Rewarded Video"), ("Budget", "Hyper-Casual", "Interstitial"), ("Flagship GPU", "Casino", "Rewarded Video")]
    fig, axs = plt.subplots(1, 4, figsize=(17, 3.9))
    for ax, (tier, genre, fmt) in zip(axs, segs):
        sub = t[(t.device_tier == tier) & (t.publisher_genre == genre) & (t.ad_format == fmt)]
        row = (sub if len(sub) else t).sample(1, random_state=3)
        r = eng.valuate_records(row.to_dict("records"), target_roas=ctx["cfg"]["auction"]["target_roas"], return_curve=True)
        g, s, f = r["grid"][0].cpu().numpy(), r["surplus_curve"][0].cpu().numpy(), r["cdf"][0].cpu().numpy()
        ev, bid = float(r["ev"][0]), float(r["shaded_bid_unpaced"][0])
        ax.plot(g, s, color=C["blue"], lw=2, label="(E[V]-b)·F(b|x)")
        ax2 = ax.twinx(); ax2.plot(g, f, color=C["orange"], lw=1.2, ls="--"); ax2.set_ylim(0, 1.02); ax2.grid(False)
        ax.axvline(bid, color=C["green"], ls=":", lw=2); ax.axvline(ev, color=C["red"], ls=":", lw=1.5)
        ax.set_title(f"{tier} · {genre}\n{fmt} | E[V]=${ev:,.1f}  b*=${bid:,.1f}", fontsize=9)
        ax.set_xlabel("bid (eCPM $)")
    axs[0].set_ylabel("expected surplus (eCPM $)")
    axs[0].legend(["surplus", "b* (shaded)", "E[V] (unshaded)"], fontsize=7, loc="upper left")
    return _save(fig, "bid_shading_surplus_curves.png")


def plot_pacing(ctx) -> str:
    sim = ctx["sim"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    x = np.arange(1, len(sim["pacing"]["lambda"]) + 1) / len(sim["pacing"]["lambda"]) * 24
    for k, tr in sim["trajectories"].items():
        ax[0].plot(x, tr["cum_spend"], label=STRAT_LBL[k], color=STRAT_COL[k], lw=2.2 if k == "shaded_pid" else 1.5)
    ax[0].plot(x, sim["pacing"]["target_cum_spend"], "k--", lw=1.2, label="PID target curve")
    ax[0].axhline(sim["budget"], color=C["red"], ls=":", lw=1); ax[0].set_xlabel("hour of day"); ax[0].set_ylabel("cumulative spend ($)")
    ax[0].set_title("Budget pacing: static strategies exhaust budget early"); ax[0].legend(fontsize=7)
    ax[1].plot(x, sim["pacing"]["lambda"], color=C["green"], lw=2); ax[1].axhline(1, color=C["grey"], ls="--")
    ax[1].set_title("PID bid multiplier λ_t"); ax[1].set_xlabel("hour of day")
    for k, tr in sim["trajectories"].items():
        ax[2].plot(x, tr["cum_profit"], color=STRAT_COL[k], label=STRAT_LBL[k], lw=2.2 if k == "shaded_pid" else 1.5)
    ax[2].set_title("Cumulative net profit ($, realised D30)"); ax[2].set_xlabel("hour of day")
    return _save(fig, "pid_budget_pacing_trajectory.png")


def plot_auction_strategies(ctx) -> str:
    res = ctx["sim"]["results"]
    keys = ["naive_cpi", "unshaded_value", "shaded_unpaced", "shaded_pid"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.9))
    for a, (m, ttl, fmt) in zip(ax, [("net_profit", "Net profit ($)", "{:,.0f}"), ("roas_d30", "Actual D30 ROAS", "{:.2f}"), ("whale_capture_rate", "Whale capture rate", "{:.0%}"), ("win_rate", "Win rate", "{:.0%}")]):
        vals = [res[k][m] for k in keys]
        b = a.bar([STRAT_LBL[k].replace(" ", "\n", 1) for k in keys], vals, color=[STRAT_COL[k] for k in keys])
        for r, v in zip(b, vals):
            a.text(r.get_x() + r.get_width() / 2, r.get_height(), fmt.format(v), ha="center", va="bottom", fontsize=8)
        a.set_title(ttl); a.tick_params(axis="x", labelsize=7)
    return _save(fig, "auction_strategy_comparison.png")


def plot_teacher(ctx) -> list[str]:
    imp = ctx["tmet"]["feature_importance_gain"]
    top = list(imp.items())[:14][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([k for k, _ in top], [v for _, v in top], color=[C["orange"] if k in ("tutorial_completed", "tutorial_duration_sec", "d0_sessions", "d1_retained", "d1_level_reached", "d0_ad_views", "d0_iap_count") else C["blue"] for k, _ in top])
    ax.set_title("D0/D1 telemetry teacher: gain importance\n(orange = post-install telemetry, unavailable at bid time)"); ax.set_xlabel("share of total gain")
    p1 = _save(fig, "teacher_feature_importance.png")
    t, pt = ctx["test_df"], ctx["pt"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    m = ctx["mature_t"]
    tp = ctx["teacher"].predict(t[m], 30)["total"]
    ax[0].scatter(t.ltv_d30[m], tp, s=6, alpha=0.4, color=C["orange"], label=f"teacher R²={ctx['ev']['teacher_vs_student_mature']['teacher_r2']:.2f}")
    ax[0].scatter(t.ltv_d30[m], pt["pltv30"][m], s=6, alpha=0.4, color=C["blue"], label=f"student R²={ctx['ev']['teacher_vs_student_mature']['student_r2']:.2f}")
    lim = [0.05, 3000]; ax[0].plot(lim, lim, "k--", lw=1); ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlim(lim); ax[0].set_ylim(0.05, 3000)
    ax[0].set_xlabel("true D30 LTV ($)"); ax[0].set_ylabel("predicted ($)"); ax[0].set_title("Mature test cohorts: teacher vs student vs truth"); ax[0].legend()
    r = ctx["recent_t"]
    ps = ctx["pseudo"].set_index("imp_id").loc[t.imp_id[r].values, "pseudo_total_d30"].to_numpy()
    ax[1].scatter(ps, pt["pltv30"][r], s=7, alpha=0.5, color=C["green"])
    ax[1].plot(lim, lim, "k--", lw=1); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlim(lim); ax[1].set_ylim(0.05, 3000)
    cc = np.corrcoef(np.log(ps + 0.05), np.log(pt["pltv30"][r] + 0.05))[0, 1]
    ax[1].set_xlabel("teacher pseudo-label D30 ($)"); ax[1].set_ylabel("student pLTV D30 ($)"); ax[1].set_title(f"Recent (immature) cohorts: student ↔ teacher (log-corr {cc:.2f})")
    return [p1, _save(fig, "student_teacher_alignment.png")]


def plot_training(ctx) -> str:
    h, h0 = ctx["hist"], ctx["hist0"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    e = [x["epoch"] for x in h]
    ax[0].plot(e, [x["train_loss"] for x in h], color=C["blue"], label="train"); ax[0].plot(e, [x["val_total"] for x in h], color=C["orange"], label="val")
    if h0:
        ax[0].plot([x["epoch"] for x in h0], [x["val_total"] for x in h0], color=C["grey"], ls="--", label="val (no distill)")
    ax[0].set_title("Student total loss (GPU, AMP)"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(e, [x["val_esmm"] for x in h], color=C["green"], label="ESMM (ctr + ipm)"); ax[1].plot(e, [x["val_zilln"] for x in h], color=C["red"], label="ZILLN (weighted)")
    ax[1].set_title("Validation components"); ax[1].set_xlabel("epoch"); ax[1].legend()
    s = ctx["shist"]
    ax[2].plot([x["epoch"] for x in s], [x["train_nll"] for x in s], color=C["blue"], label="train"); ax[2].plot([x["epoch"] for x in s], [x["val_nll"] for x in s], color=C["orange"], label="val")
    ax[2].set_title("Censored survival shader NLL"); ax[2].set_xlabel("epoch"); ax[2].legend()
    return _save(fig, "training_convergence.png")


def plot_heatmap(ctx) -> str:
    df = ctx["df"]
    i = df[df.installed == 1]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for a, fmt in zip(ax, ["Playable", "Interstitial"]):
        d = i[i.ad_format == fmt]
        pv = d.pivot_table(index="gt_device_tier", columns="publisher_genre", values="ltv_d30", aggfunc="mean").reindex(["Flagship GPU", "Mid-Range", "Budget"])
        sns.heatmap(pv, annot=True, fmt=".1f", cmap="viridis", ax=a, cbar_kws={"label": "mean D30 LTV per installer ($)"})
        a.set_title(f"{fmt} ads: device tier × genre"); a.set_xlabel(""); a.set_ylabel("")
    return _save(fig, "segment_ltv_heatmap.png")


def plot_latency(ctx) -> str:
    import json
    lat = ctx["ev"]["latency_engine_single_ms"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(["p50", "p95", "p99"], [lat["p50_ms"], lat["p95_ms"], lat["p99_ms"]], color=[C["green"], C["orange"], C["red"]])
    ax.axhline(ctx["cfg"]["api"]["latency_sla_ms"], color="k", ls="--", lw=1, label="15 ms SLA"); ax.set_ylabel("ms (single impression, GPU)"); ax.legend()
    ax.set_title("Engine inference latency (valuation + shading)")
    return _save(fig, "engine_latency_percentiles.png")


def render_all(ctx) -> list[str]:
    _style()
    paths = [plot_ltv_heavy_tail(ctx["df"]), plot_calibration(ctx), plot_decile_lift(ctx), plot_surplus_curves(ctx), plot_pacing(ctx),
             plot_auction_strategies(ctx), *plot_teacher(ctx), plot_training(ctx), plot_heatmap(ctx), plot_latency(ctx)]
    log.info("rendered %d plots at %d DPI", len(paths), DPI)
    return paths
