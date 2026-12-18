"""Offline counterfactual evaluation: SAC (+guardrails) vs PID vs Linear vs Unpaced on identical scenarios."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from .auction_env import VecAuctionEnv
from .rl_pacing_agent import PIDController, GuardrailLayer, aug, compose_alpha, pacing_ctx

POLICIES = ["Unpaced", "Linear", "PID", "SAC"]


@torch.no_grad()
def rollout(env: VecAuctionEnv, scn, policy: str, cfg, agent=None, record=True):
    n, T, d = scn["n"], env.T, env.dev
    obs = env.reset(scn, clamp_slew=(policy != "Unpaced"))
    pid = PIDController(cfg); pid.reset(n, d)
    guard = GuardrailLayer(cfg); guard.reset(n, d)
    a_lin = ((scn["B"] / scn["fc_spend_nat"].sum(1).clamp_min(1e-6)).clamp(0.05, 4.0) ** 0.5).clamp(0.2, 2.0)
    last_spend = torch.zeros(n, device=d)
    tr = {k: [] for k in ("cum", "alpha", "spend", "value", "cpc", "win", "fallback", "breaker", "slew")} if record else None
    for t in range(T):
        ctx = pacing_ctx(env)
        a_pid = pid.act(**ctx)
        pause = None; flags = None
        if policy == "Unpaced":
            alpha = torch.ones(n, device=d)
        elif policy == "Linear":
            alpha, pause, flags = guard.apply(a_lin, a_pid, env.prev_alpha, env.last_cpc_ratio, env.cum, scn["B"], last_spend, use_fallback=False)
        elif policy == "PID":
            alpha, pause, flags = guard.apply(a_pid, a_pid, env.prev_alpha, env.last_cpc_ratio, env.cum, scn["B"], last_spend, use_fallback=False)
        else:
            a_agent = compose_alpha(agent.act(aug(obs, a_pid)), a_pid)
            alpha, pause, flags = guard.apply(a_agent, a_pid, env.prev_alpha, env.last_cpc_ratio, env.cum, scn["B"], last_spend, use_fallback=True)
        obs, r, done, info = env.step(alpha, pause)
        last_spend = info["spend"]
        if record:
            tr["cum"].append(info["cum"]); tr["alpha"].append(info["alpha"]); tr["spend"].append(info["spend"])
            tr["value"].append(info["conv_value_click"]); tr["cpc"].append(info["cpc"]); tr["win"].append(info["win"])
            z = torch.zeros(n, dtype=torch.bool, device=d)
            tr["fallback"].append(flags["fallback"] if flags else z); tr["breaker"].append(flags["breaker"] if flags else z)
            tr["slew"].append(flags["slew"] if flags else z)
    m = env.metrics()
    out = {k: v.detach().cpu().numpy() for k, v in m.items()}
    out["track_err"] = (torch.stack(tr["cum"], 1) - scn["S_star"]).abs().mean(1).div(scn["B"]).cpu().numpy() if record else None
    if record:
        out["traces"] = {k: torch.stack(v, 1).float().cpu().numpy() for k, v in tr.items()}
    return out


def summarize(res: dict) -> dict:
    return {"total_portfolio_value": float(res["value"].sum()), "mean_value": float(res["value"].mean()),
            "roas": float(res["value"].sum() / max(res["spend"].sum(), 1e-9)),
            "budget_utilization_pct": float(100 * res["util"].mean()),
            "early_exhaustion_rate_pct": float(100 * res["early"].mean()),
            "mean_traj_error_pct_of_budget": float(100 * np.mean(res["track_err"])) if res.get("track_err") is not None else None}


def evaluate(cfg, env, make_scn, agent, root: Path, n=2048, logger=None, seed=999):
    report = {"n_scenarios": n, "scenarios": {}}
    raw = {}
    for name, stress in (("normal", False), ("morning_cpc_spike", True)):
        g = torch.Generator(device=env.dev); g.manual_seed(seed)
        scn = make_scn(n, g, stress)
        block, raw[name] = {}, {}
        for pol in POLICIES:
            res = rollout(env, scn, pol, cfg, agent)
            block[pol] = summarize(res)
            if pol == "SAC":
                tr = res["traces"]
                block[pol]["guardrail_rates_pct"] = {"fallback_to_pid": float(100 * tr["fallback"].mean()), "circuit_breaker": float(100 * tr["breaker"].mean()),
                                                     "slew_clamp": float(100 * tr["slew"].mean())}
            raw[name][pol] = res
        pid_v, sac_v = raw[name]["PID"]["value"], raw[name]["SAC"]["value"]
        diff = sac_v - pid_v
        block["SAC_vs_PID"] = {"value_lift_pct": float(100 * diff.sum() / pid_v.sum()),
                               "value_lift_ci95_pct": float(196 * diff.std() / np.sqrt(len(diff)) / pid_v.mean()),
                               "paired_win_rate_pct": float(100 * (diff > 0).mean())}
        unp = raw[name]["Unpaced"]["value"]
        block["SAC_vs_Unpaced"] = {"value_lift_pct": float(100 * (sac_v.sum() - unp.sum()) / unp.sum())}
        report["scenarios"][name] = block
        if logger:
            logger.info("[%s] %s", name, json.dumps({p: {k: round(v, 3) for k, v in block[p].items() if isinstance(v, float)} for p in POLICIES}))
            logger.info("[%s] SAC vs PID: %s", name, block["SAC_vs_PID"])
    mdir = root / cfg["paths"]["metrics"]; mdir.mkdir(parents=True, exist_ok=True)
    (mdir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report, raw


def plot_eval(report, raw, cfg, root: Path, curve=None):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pl = root / cfg["paths"]["plots"]; pl.mkdir(parents=True, exist_ok=True)
    cols = {"Unpaced": "#9aa0a6", "Linear": "#f4b400", "PID": "#4285f4", "SAC": "#0f9d58"}
    fig, ax = plt.subplots(2, 4, figsize=(18, 7))
    keys = [("mean_value", "Mean value / campaign-day"), ("roas", "ROAS"), ("budget_utilization_pct", "Budget utilisation %"),
            ("early_exhaustion_rate_pct", "Early exhaustion rate %")]
    for r, sc in enumerate(report["scenarios"]):
        for c, (k, t) in enumerate(keys):
            vals = [report["scenarios"][sc][p][k] for p in POLICIES]
            ax[r, c].bar(POLICIES, vals, color=[cols[p] for p in POLICIES]); ax[r, c].set_title(f"{t}\n[{sc}]", fontsize=9)
            for i, v in enumerate(vals): ax[r, c].text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout(); fig.savefig(pl / "evaluation_comparison.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for a, sc in zip(ax, raw):
        t = np.arange(96) / 4
        for p in POLICIES:
            a.plot(t, raw[sc][p]["traces"]["cum"].mean(0), color=cols[p], label=p)
        a.set_title(f"Mean cumulative spend [{sc}]"); a.set_xlabel("hour"); a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(pl / "cumulative_spend_trajectories.png", dpi=130); plt.close(fig)
    if curve:
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        e = [c["episode"] for c in curve]
        ax[0].plot(e, [c["reward"] for c in curve]); ax[0].set_title("SAC training: episode reward")
        ax[1].plot(e, [c["value"] for c in curve]); ax[1].set_title("SAC training: mean value")
        ax[2].plot(e, [c["early"] for c in curve], label="early-exhaustion"); ax[2].plot(e, [c["util"] - 1 for c in curve], label="util-1")
        ax[2].legend(); ax[2].set_title("SAC training: guard metrics")
        for a in ax: a.set_xlabel("episode (batch of parallel auctions)"); a.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(pl / "sac_training_curves.png", dpi=130); plt.close(fig)
