"""Shared inference runtime used by the Flask API and the Streamlit UI (loads artifacts from output/)."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import torch
from .device import load_config, get_device, ROOT, device_info
from ..models.response_curves import CurveSet
from ..models import portfolio_solver as ps
from ..models.auction_env import VecAuctionEnv
from ..models.rl_pacing_agent import SACAgent, PIDController, GuardrailLayer, aug, compose_alpha, pacing_ctx
from ..models.evaluator import rollout, POLICIES


class Runtime:
    def __init__(self, cfg=None):
        self.cfg = cfg or load_config(); self.dev = get_device()
        d, m = ROOT / self.cfg["paths"]["data"], ROOT / self.cfg["paths"]["models"]
        self.ready = (m / "response_curves.pt").exists() and (d / "campaigns.parquet").exists()
        self.versions = {}
        if not self.ready:
            return
        self.camp = pd.read_parquet(d / "campaigns.parquet")
        self.stats = pd.read_parquet(d / "campaign_stats.parquet")
        self.profiles = np.load(d / "tensors.npz")["profiles"]
        self.curves = CurveSet.from_state(torch.load(m / "response_curves.pt")).to(self.dev)
        self.env = VecAuctionEnv(self.cfg, self.dev)
        self.agent = None
        if (m / "sac_actor.pt").exists():
            self.agent = SACAgent(self.cfg, self.dev).load(m / "sac_actor.pt")
        self.versions = {"response_curves": "hill-gpu-v1", "sac_actor": "sac-residual-v1" if self.agent else "missing (PID only)",
                         "forecaster": "lstm-attn+xgb-gpu" if (m / "lstm_forecaster.pt").exists() else "missing"}
        self.names = self.cfg["data"]["channels"]

    def health(self):
        return {"status": "ok" if self.ready else "degraded", "models_loaded": self.ready, "versions": self.versions, **device_info()}

    # ----------------------------------------------------------------- macro
    def optimize(self, budget, bid_min=None, bid_max=None, share_bounds=None, campaign_ids=None, method="primal_dual", roas_floor=None):
        s = self.cfg["solver"]; bmin = bid_min or s["bid_min"]; bmax = bid_max or s["bid_max"]
        ids = np.arange(len(self.camp)) if campaign_ids is None else np.asarray(campaign_ids, dtype=int)
        cs = CurveSet(*[getattr(self.curves, k)[ids] for k in ("vmax", "K", "gamma", "c", "eta")])
        ch = self.camp.channel_id.values[ids]
        sb = [list(share_bounds.get(n, s["channel_share"][n])) for n in self.names] if share_bounds else [s["channel_share"][n] for n in self.names]
        base = ps.baseline_scaled_bids(cs, self.camp.b0.values[ids], budget, bmin, bmax)
        dual = ps.dual_bisection_solve(cs, budget, bmin, bmax)
        res = dual if method == "dual" else ps.primal_dual_solve(cs, budget, ch, 3, sb, roas_floor=roas_floor, bmin=bmin, bmax=bmax,
                                                                  iters=s["pgd_iters"], init=dual)
        kkt = ps.kkt_report(cs, res, ch, 3, None if method == "dual" else sb)
        return dict(ids=ids, cs=cs, base=base, res=res, dual=dual, kkt=kkt, channels=ps.channel_summary(res, ch, 3, self.names),
                    base_channels=ps.channel_summary(base, ch, 3, self.names), share_bounds=sb)

    # ----------------------------------------------------------------- micro
    def scenario(self, campaign_id, budget=None, stress=False, seed=0, noise=True):
        g = torch.Generator(device=self.dev); g.manual_seed(int(seed))
        n = 1
        scn = self.env.make_scenarios(self.stats, self.profiles, n, g, stress=stress, idx=torch.tensor([int(campaign_id)]),
                                      fc_noise=0.10 if noise else 0.0,
                                      budget=None if budget is None else torch.tensor([float(budget)], device=self.dev))
        return scn

    def simulate_day(self, campaign_id, budget=None, stress=False, seed=0, policies=None):
        scn = self.scenario(campaign_id, budget, stress, seed)
        out = {}
        for p in (policies or POLICIES):
            if p == "SAC" and self.agent is None:
                continue
            r = rollout(self.env, scn, p, self.cfg, self.agent)
            tr = {k: v[0].tolist() for k, v in r["traces"].items()}
            ex = np.nonzero(tr["cum"] and (np.array(tr["cum"]) >= 0.99 * float(scn["B"][0])))[0]
            out[p] = dict(value=float(r["value"][0]), spend=float(r["spend"][0]), roas=float(r["roas"][0]), budget_utilization_pct=float(100 * r["util"][0]),
                          early_exhaustion=bool(r["early"][0]), exhaustion_step=int(ex[0]) if len(ex) else None,
                          guardrail_triggers=dict(fallback=int(sum(tr["fallback"])), breaker=int(sum(tr["breaker"])), slew=int(sum(tr["slew"]))), trace=tr)
        return dict(budget=float(scn["B"][0]), campaign_id=int(campaign_id), stress=bool(stress), s_star=scn["S_star"][0].tolist(),
                    market_cpc_mult=scn["m"][0].tolist(), policies=out)

    def pacing_step(self, campaign_id, step, spent, budget, live_cpc, base_bid, prev_alpha=1.0, win_rate=0.5, pid_integral=0.0, pid_prev_err=0.0):
        scn = self.scenario(campaign_id, budget, False, 0, noise=False)
        env = self.env; env.reset(scn)
        t = int(np.clip(step, 0, env.T - 1))
        env.t = t; env.cum = torch.tensor([float(spent)], device=self.dev)
        env.prev_alpha = torch.tensor([float(prev_alpha)], device=self.dev); env.last_w = torch.tensor([float(win_rate)], device=self.dev)
        fc = scn["fc_cpc"][0, max(t - 1, 0)]
        ratio = torch.tensor([float(live_cpc)], device=self.dev) / fc
        env.last_cpc_ratio = ratio
        obs = env.obs()
        pid = PIDController(self.cfg); pid.reset(1, self.dev)
        pid.I = torch.tensor([float(pid_integral)], device=self.dev); pid.prev_e = torch.tensor([float(pid_prev_err)], device=self.dev)
        ctx = pacing_ctx(env)
        a_pid = pid.act(**ctx)
        a_agent = compose_alpha(self.agent.act(aug(obs, a_pid)), a_pid) if self.agent else a_pid
        guard = GuardrailLayer(self.cfg); guard.reset(1, self.dev)
        last_spend = torch.tensor([float(spent) / max(t, 1)], device=self.dev)
        alpha, pause, flags = guard.apply(a_agent, a_pid, env.prev_alpha, ratio, env.cum, scn["B"], last_spend, use_fallback=True)
        alpha_f = 0.0 if bool(pause[0]) else float(alpha[0])
        return dict(alpha=alpha_f, effective_bid=float(base_bid) * alpha_f, policy_alpha_raw=float(a_agent[0]), pid_alpha=float(a_pid[0]),
                    flags=dict(cpc_3sigma_fallback_to_pid=bool(flags["fallback"][0]), circuit_breaker=bool(pause[0]), slew_clamped=bool(flags["slew"][0])),
                    fallback_active=bool(flags["fallback"][0]), controller="PID(fallback)" if bool(flags["fallback"][0]) else ("SAC" if self.agent else "PID"),
                    cpc_ratio=float(ratio[0]), forecast_cpc=float(fc), live_cpc=float(live_cpc), cpc_3sigma_threshold=float(fc * (1 + self.cfg['guardrails']['cpc_sigma'] * self.cfg['guardrails']['cpc_rel_sigma'])), target_cum_spend=float(scn["S_star"][0, t]), spend_error_pct=float(100 * (float(spent) - scn["S_star"][0, t]) / float(scn["B"][0])))
