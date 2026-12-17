"""Vectorised GPU first-price auction benchmark: Naive CPI vs Unshaded EV vs Shaded + PID pacing."""
from __future__ import annotations

import numpy as np
import torch

from ..models.bid_shader import PIDPacer


def _spend_cap(cost: torch.Tensor, budget: float) -> torch.Tensor:
    """Keep wins (in time order) only while cumulative spend stays within budget."""
    return torch.cumsum(cost, 0) <= budget


def _summarise(name, won, cost, revenue, whale_inst, bid_made, n, extra=None) -> dict:
    spend, rev = float(cost[won].sum()), float(revenue[won].sum())
    installs = float(((revenue > 0) & won).sum())
    out = {"strategy": name, "spend": spend, "revenue_d30": rev, "net_profit": rev - spend,
           "roas_d30": rev / max(spend, 1e-9), "win_rate": float(won.sum() / max(bid_made.sum(), 1)),
           "wins": int(won.sum()), "installs": installs, "cpi": spend / max(installs, 1.0),
           "whale_capture_rate": float((whale_inst & won).sum() / max(whale_inst.sum(), 1)),
           "n_impressions": int(n)}
    if extra:
        out.update(extra)
    return out


def _trajectory(order_hour, won, cost, revenue, n_chunks) -> dict:
    """Cumulative spend/profit/ROAS sampled at n_chunks equal time slices."""
    n = len(won)
    edges = np.linspace(0, n, n_chunks + 1).astype(int)[1:]
    c = (cost * won).cumsum(0).cpu().numpy()
    r = (revenue * won).cumsum(0).cpu().numpy()
    sp, rv = c[edges - 1], r[edges - 1]
    return {"cum_spend": sp.tolist(), "cum_revenue": rv.tolist(), "cum_profit": (rv - sp).tolist(),
            "cum_roas": (rv / np.maximum(sp, 1e-9)).tolist()}


@torch.no_grad()
def run_auction(sim: dict, cfg: dict, target_roas: float | None = None, budget_fraction: float | None = None,
                cpi_target: float | None = None, seed: int = 0, shading_fn=None) -> dict:
    """sim holds per-impression GPU/np arrays:
       ev (E[V] eCPM), shaded_bid (b* eCPM), floor, gt_clearing, pipm, revenue (realised D30), is_whale_install, hour.
    Spend is in dollars: cost = bid_ecpm / 1000 per won impression (first price)."""
    dev = sim["ev"].device
    ac = cfg["auction"]
    roas = target_roas or ac["target_roas"]
    frac = budget_fraction if budget_fraction is not None else ac["budget_fraction"]
    n = sim["ev"].shape[0]
    g = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.argsort(sim["hour"].float().cpu() + torch.rand(n, generator=g)).to(dev)     # time order, random within hour
    S = {k: v[order] for k, v in sim.items() if torch.is_tensor(v)}
    floor, clr, rev = S["floor"], S["gt_clearing"], S["revenue"]
    whale_inst = S["is_whale_install"].bool()
    n_chunks = ac["n_chunks"]

    # ---- 1. Naive static CPI bidding: pIPM_hat * CPI * 1000 (flat value per install)
    cpi = cpi_target if cpi_target is not None else float(sim["mean_ltv30"]) / roas
    bid_cpi = S["pipm"] * cpi * 1000.0
    # ---- 2. Unshaded pIPM x pLTV value bidding: bid = E[V]
    bid_ev = S["ev"].clone()

    def settle(bid):
        made = (bid >= floor) & (bid > 0)
        won = made & (bid >= clr)
        return made, won, bid / 1000.0

    made_ev, won_ev, cost_ev = settle(bid_ev)
    budget = frac * float(cost_ev[won_ev].sum())
    results, traj = {}, {}
    for name, bid in (("naive_cpi", bid_cpi), ("unshaded_value", bid_ev)):
        made, won, cost = settle(bid)
        won = won & _spend_cap(cost * won, budget)
        results[name] = _summarise(name, won, cost, rev, whale_inst, made, n)
        traj[name] = _trajectory(S["hour"], won, cost, rev, n_chunks)
    # ---- 3. Censored bid shading + PID pacing (chunked time loop)
    pacer = PIDPacer(**{k: ac_v for k, ac_v in cfg["pid"].items()})
    edges = np.linspace(0, n, n_chunks + 1).astype(int)
    spent, lam_hist, tgt_hist, spend_hist = 0.0, [], [], []
    won_all = torch.zeros(n, dtype=torch.bool, device=dev)
    made_all = torch.zeros(n, dtype=torch.bool, device=dev)
    cost_all = torch.zeros(n, device=dev)
    lam = 1.0
    for k in range(n_chunks):
        a, b = edges[k], edges[k + 1]
        target = budget * (k / n_chunks)                       # linear-in-traffic target spend curve
        lam = pacer.step(spent, target, budget) if k > 0 else 1.0
        bid = torch.minimum(lam * S["shaded_bid"][a:b], S["ev"][a:b])
        made = (bid >= floor[a:b]) & (bid > 0)
        won = made & (bid >= clr[a:b])
        cost = bid / 1000.0
        ok = torch.cumsum(cost * won, 0) + spent <= budget
        won = won & ok
        spent += float((cost * won).sum())
        won_all[a:b], made_all[a:b], cost_all[a:b] = won, made, cost
        lam_hist.append(lam); tgt_hist.append(target + budget / n_chunks); spend_hist.append(spent)
    results["shaded_pid"] = _summarise("shaded_pid", won_all, cost_all, rev, whale_inst, made_all, n,
                                       {"mean_lambda": float(np.mean(lam_hist))})
    traj["shaded_pid"] = _trajectory(S["hour"], won_all, cost_all, rev, n_chunks)
    # unpaced shaded (ablation: shading without PID)
    bid_sh = S["shaded_bid"]
    made, won, cost = settle(bid_sh)
    won = won & _spend_cap(cost * won, budget)
    results["shaded_unpaced"] = _summarise("shaded_unpaced", won, cost, rev, whale_inst, made, n)
    traj["shaded_unpaced"] = _trajectory(S["hour"], won, cost, rev, n_chunks)
    return {"budget": budget, "target_roas": roas, "budget_fraction": frac, "cpi_target": cpi, "results": results, "trajectories": traj,
            "pacing": {"lambda": lam_hist, "target_cum_spend": tgt_hist, "actual_cum_spend": spend_hist}}
