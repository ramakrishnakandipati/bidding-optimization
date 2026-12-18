"""SAC pacing agent (PyTorch/CUDA) + PID controller + production guardrails."""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .auction_env import OBS_DIM, VecAuctionEnv, slew_clamp


# ======================================================================= PID + guardrails
class PIDController:
    """Feed-forward (re-planned from forecast) + PID on cumulative-spend error vs the ideal trajectory S*."""

    def __init__(self, cfg):
        self.kp, self.ki, self.kd = cfg["pid"]["kp"], cfg["pid"]["ki"], cfg["pid"]["kd"]
        self.cpc_p = cfg["pid"].get("cpc_power", 0.0)
        self.lo, self.hi = cfg["env"]["alpha_min"], cfg["env"]["alpha_max"]

    def reset(self, n, device):
        self.I = torch.zeros(n, device=device); self.prev_e = torch.zeros(n, device=device)

    def act(self, cum, B, target, nat_remaining, cpc_ratio=None, update=True):
        """cum, B, target (S* at end of this step), nat_remaining (forecast spend at alpha=1 for remaining steps)."""
        rem = (B - cum).clamp_min(1e-6)
        ff = (rem / nat_remaining.clamp_min(1e-6)).clamp(0.05, 4.0) ** 0.5     # spend ~ alpha^~2 around alpha~1
        e = (target - cum) / B * 4.0
        I = (self.I + e).clamp(-3, 3)
        D = e - self.prev_e
        if update:
            self.I, self.prev_e = I, e
        a = ff * (1.0 + self.kp * e + self.ki * I + self.kd * D)
        if cpc_ratio is not None and self.cpc_p:                                  # cost-aware: back off when live CPC > forecast
            a = a * cpc_ratio.clamp(0.7, 3.0) ** (-self.cpc_p)
        return a.clamp(self.lo, self.hi)


class GuardrailLayer:
    """Order: (1) 3-sigma CPC test -> PID fallback, (2) hard circuit breaker, (3) slew-rate clamp."""

    def __init__(self, cfg):
        g = cfg["guardrails"]
        self.slew, self.breaker, self.sig = g["slew"], g["breaker_mult"], g["cpc_sigma"] * g["cpc_rel_sigma"]
        self.rec = g["fallback_recover_steps"]
        self.lo, self.hi = cfg["env"]["alpha_min"], cfg["env"]["alpha_max"]

    def reset(self, n, device):
        self.fallback = torch.zeros(n, dtype=torch.bool, device=device)
        self.calm = torch.zeros(n, device=device)

    def apply(self, a_agent, a_pid, prev_alpha, cpc_ratio, cum, B, last_spend, use_fallback=True):
        """cpc_ratio = live CPC / forecast CPC. Returns (alpha_cmd, pause_mask, flags)."""
        spike = cpc_ratio > 1.0 + self.sig
        calm_now = cpc_ratio <= 1.0 + self.sig / 3
        self.calm = torch.where(spike, torch.zeros_like(self.calm), torch.where(calm_now, self.calm + 1, self.calm))
        self.fallback = (self.fallback | spike) & ~(self.calm >= self.rec) if use_fallback else torch.zeros_like(self.fallback)
        a = torch.where(self.fallback, a_pid, a_agent)
        projected = cum + last_spend * (a / prev_alpha.clamp_min(1e-3)) ** 2
        pause = (cum >= self.breaker * B) | (projected > self.breaker * B)
        a_slew = slew_clamp(a, prev_alpha, self.slew, self.lo, self.hi)
        flags = dict(fallback=self.fallback.clone(), breaker=pause, slew=(a_slew - a).abs() > 1e-6)
        return a_slew, pause, flags


# ======================================================================= SAC
LO, HI = math.log(0.2), math.log(2.0)
AGENT_IN = OBS_DIM + 1          # env observation + log(alpha_pid) hint
RES = 0.5                       # residual range: alpha = alpha_pid * exp(RES * a),  a in [-1, 1]


def aug(obs, a_pid):
    return torch.cat([obs, torch.log(a_pid.clamp_min(1e-3))[:, None]], 1)


def compose_alpha(a, a_pid, lo=0.2, hi=2.0):
    """Residual SAC action on top of the PID multiplier -> alpha in [0.2, 2.0]."""
    return (a_pid * torch.exp(RES * a)).clamp(lo, hi)


def residual_from_alpha(alpha, a_pid):
    return (torch.log(alpha.clamp_min(1e-3) / a_pid.clamp_min(1e-3)) / RES).clamp(-0.999, 0.999)


def a_to_alpha(a, lo=LO, hi=HI):     # a in [-1,1] -> alpha in [0.2, 2.0] (log-uniform)
    return torch.exp(lo + (a + 1) * 0.5 * (hi - lo))


def alpha_to_a(alpha, lo=LO, hi=HI):
    return (2 * (torch.log(alpha.clamp_min(1e-6)) - lo) / (hi - lo) - 1).clamp(-0.999, 0.999)


def mlp(i, o, h):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Actor(nn.Module):
    def __init__(self, h):
        super().__init__(); self.net = mlp(AGENT_IN, 2, h)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01); self.net[-1].bias.copy_(torch.tensor([0.0, -1.0]))

    def forward(self, o, deterministic=False):
        mu, ls = self.net(o).chunk(2, -1)
        ls = ls.clamp(-5, 1)
        if deterministic:
            return torch.tanh(mu), None
        u = mu + ls.exp() * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mu) / ls.exp()) ** 2 - ls - 0.5 * math.log(2 * math.pi)).sum(-1) - torch.log(1 - a ** 2 + 1e-6).sum(-1)
        return a, logp


class SACAgent:
    def __init__(self, cfg, device):
        s = cfg["sac"]; self.dev, self.g, self.tau, self.bs = device, s["gamma"], s["tau"], s["batch_size"]
        self.actor = Actor(s["hidden"]).to(device)
        self.q1, self.q2 = mlp(AGENT_IN + 1, 1, s["hidden"]).to(device), mlp(AGENT_IN + 1, 1, s["hidden"]).to(device)
        self.t1, self.t2 = mlp(AGENT_IN + 1, 1, s["hidden"]).to(device), mlp(AGENT_IN + 1, 1, s["hidden"]).to(device)
        self.t1.load_state_dict(self.q1.state_dict()); self.t2.load_state_dict(self.q2.state_dict())
        self.log_ent = torch.tensor(math.log(0.1), device=device, requires_grad=True)
        self.target_ent = -1.0
        self.oa = torch.optim.Adam(self.actor.parameters(), lr=s["lr"])
        self.oq = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=s["lr"])
        self.oe = torch.optim.Adam([self.log_ent], lr=s["lr"])
        cap = s["buffer_size"]; self.cap, self.ptr, self.size = cap, 0, 0
        self.B = dict(o=torch.zeros(cap, AGENT_IN, device=device), a=torch.zeros(cap, 1, device=device),
                      r=torch.zeros(cap, device=device), o2=torch.zeros(cap, AGENT_IN, device=device), d=torch.zeros(cap, device=device))

    def add(self, o, a, r, o2, d):
        n = o.shape[0]; idx = (torch.arange(n, device=self.dev) + self.ptr) % self.cap
        for k, v in zip("o a r o2 d".split(), (o, a, r, o2, d)):
            self.B[k][idx] = v
        self.ptr = (self.ptr + n) % self.cap; self.size = min(self.size + n, self.cap)

    def update(self):
        i = torch.randint(0, self.size, (self.bs,), device=self.dev)
        o, a, r, o2, d = (self.B[k][i] for k in "o a r o2 d".split())
        ent = self.log_ent.exp().detach()
        with torch.no_grad():
            a2, lp2 = self.actor(o2)
            x2 = torch.cat([o2, a2], -1)
            qt = torch.min(self.t1(x2), self.t2(x2)).squeeze(-1) - ent * lp2
            y = r + self.g * (1 - d) * qt
        x = torch.cat([o, a], -1)
        lq = F.mse_loss(self.q1(x).squeeze(-1), y) + F.mse_loss(self.q2(x).squeeze(-1), y)
        self.oq.zero_grad(); lq.backward(); self.oq.step()
        an, lp = self.actor(o); xn = torch.cat([o, an], -1)
        la = (ent * lp - torch.min(self.q1(xn), self.q2(xn)).squeeze(-1)).mean()
        self.oa.zero_grad(); la.backward(); self.oa.step()
        le = -(self.log_ent * (lp.detach() + self.target_ent)).mean()
        self.oe.zero_grad(); le.backward(); self.oe.step()
        with torch.no_grad():
            for q, t in ((self.q1, self.t1), (self.q2, self.t2)):
                for p, tp in zip(q.parameters(), t.parameters()):
                    tp.mul_(1 - self.tau).add_(self.tau * p)
        return lq.item(), la.item()

    @torch.no_grad()
    def act(self, obs, deterministic=True):
        a, _ = self.actor(obs, deterministic)
        return a.squeeze(-1)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"actor": self.actor.state_dict(), "obs_dim": AGENT_IN}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.dev, weights_only=True); self.actor.load_state_dict(ck["actor"]); return self


def pacing_ctx(env: VecAuctionEnv):
    t = min(env.t, env.T - 1)
    return dict(cum=env.cum, B=env.s["B"], target=env.s["S_star"][:, t], nat_remaining=env.nat_suffix[:, t], cpc_ratio=env.last_cpc_ratio)


def train_sac(cfg, env: VecAuctionEnv, make_scn, device, iterations=None, logger=None):
    s = cfg["sac"]; iters = iterations or s["iterations"]
    agent = SACAgent(cfg, device); pid = PIDController(cfg); n = cfg["env"]["n_envs"]
    scn = make_scn(n); obs = env.reset(scn); pid.reset(n, device)
    curve, ep_r, ep = [], torch.zeros(n, device=device), 0
    guard = GuardrailLayer(cfg); guard.reset(n, device); last_spend = torch.zeros(n, device=device)
    for it in range(iters):
        with torch.no_grad():
            a_pid = pid.act(**pacing_ctx(env)); x = aug(obs, a_pid)
            if it < s["warmup_iters"]:                                # near-PID exploration warm-up
                a_raw = 0.4 * torch.randn(n, device=device).clamp(-2, 2)
            else:
                a_raw = agent.actor(x)[0].squeeze(-1)
            # the agent is trained *inside* the production guardrails (CPC 3-sigma PID fallback, breaker, slew clamp)
            alpha, pause, _ = guard.apply(compose_alpha(a_raw, a_pid), a_pid, env.prev_alpha, env.last_cpc_ratio, env.cum, env.s["B"], last_spend)
            o2, r, done, info = env.step(alpha, pause)
            last_spend = info["spend"]
            a_exec = residual_from_alpha(info["alpha"], a_pid)
            x2 = aug(o2, pid.act(**pacing_ctx(env), update=False))
            agent.add(x, a_exec[:, None], r, x2, torch.full_like(r, float(done)))
        ep_r += r; obs = o2
        if agent.size > 5000:
            for _ in range(s["updates_per_iter"]):
                lq, la = agent.update()
        if done:
            m = env.metrics(); ep += 1
            curve.append(dict(episode=ep, iteration=it, reward=float(ep_r.mean()), value=float(m["value"].mean()),
                              util=float(m["util"].mean()), early=float(m["early"].mean()), roas=float(m["roas"].mean())))
            if logger and ep % 3 == 0:
                logger.info("SAC ep%d it%d reward=%.3f util=%.3f early=%.3f roas=%.3f ent=%.3f", ep, it, curve[-1]["reward"],
                            curve[-1]["util"], curve[-1]["early"], curve[-1]["roas"], agent.log_ent.detach().exp().item())
            scn = make_scn(n); obs = env.reset(scn); pid.reset(n, device); guard.reset(n, device); last_spend.zero_(); ep_r.zero_()
    return agent, curve
