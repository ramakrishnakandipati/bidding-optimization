"""Vectorised GPU intraday auction replay simulator (96 x 15-min steps) + Gymnasium wrapper.

Per step, with pacing multiplier alpha applied to the baseline bid b*:
  win-rate  w = a^k / (a^k + (kappa*m_t)^k)          (m_t = relative market clearing price, mean ~1)
  paid CPC  = cpc_e * m_t * (0.7 + 0.3 w)
  clicks    = V_t * w ;  spend = clicks*CPC (clipped at the 1.02*B platform hard stop)
  conversions = clicks * q_t, credited `conv_delay_steps` later (flushed at day end).
Exogenous stress: stochastic multi-step competitor CPC surges (+ optional forced morning spike).
"""
from __future__ import annotations
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces

OBS_DIM = 9
K_WIN, KAPPA = 2.5, 0.85


def build_campaign_stats(df, camp):
    g = df.groupby("campaign_id")
    day = df.day.nunique()
    st = camp[["campaign_id", "channel_id", "value_per_conv"]].copy()
    st["cpc_e"] = (g.spend.sum() / g.clicks.sum()).values
    st["spend_ref"] = (g.spend.sum() / day).values
    st["cvr_e"] = (g.conversions.sum() / g.clicks.sum()).values
    return st


def _expand(x, steps):                     # [B,24] -> [B,steps]
    return x.repeat_interleave(steps // 24, dim=1)


def slew_clamp(alpha, prev, slew, lo, hi):
    """|alpha_t - alpha_{t-1}| <= slew, then clip to [lo,hi]."""
    return torch.minimum(torch.maximum(alpha, prev - slew), prev + slew).clamp(lo, hi)


class VecAuctionEnv:
    def __init__(self, cfg, device):
        e = cfg["env"]
        self.cfg, self.dev = cfg, device
        self.T, self.delay = e["steps"], e["conv_delay_steps"]
        self.a_lo, self.a_hi = e["alpha_min"], e["alpha_max"]
        self.slew = cfg["guardrails"]["slew"]
        self.cap_mult = cfg["guardrails"]["breaker_mult"]
        self.surge_prob = e["surge_prob"]
        self.early_frac = 0.85

    # ------------------------------------------------------------ scenarios
    def make_scenarios(self, stats, profiles, n, gen: torch.Generator, stress=False, idx=None,
                       fc_noise=0.10, budget_range=(0.6, 0.9), budget=None, forecast=None, stress_frac=0.0):
        """stats: DataFrame from build_campaign_stats; profiles: array [3(ch),3(vol,cvr,comp),24].
        forecast: optional dict(vol_hat,q_hat) [n,24] overriding the noisy-profile forecast (e.g. real forecaster)."""
        d, T = self.dev, self.T
        rnd = lambda *s: torch.rand(*s, generator=gen, device=d)
        randn = lambda *s: torch.randn(*s, generator=gen, device=d)
        S = {k: torch.tensor(stats[k].values, dtype=torch.float32, device=d) for k in ("channel_id", "value_per_conv", "cpc_e", "spend_ref", "cvr_e")}
        if idx is None:
            idx = torch.randint(0, len(stats), (n,), generator=gen, device=d)
        idx = idx.to(d)
        ch = S["channel_id"][idx].long()
        P = torch.tensor(profiles, dtype=torch.float32, device=d)[ch]            # n,3,24
        vol_p, cvr_p, comp_p = P[:, 0], P[:, 1], P[:, 2]
        ln = lambda sig, *s: torch.exp(sig * randn(*s))
        fc_vol = vol_p * ln(fc_noise, n, 24) if forecast is None else torch.tensor(forecast["vol_hat"], dtype=torch.float32, device=d)
        fc_q = cvr_p * ln(fc_noise, n, 24) if forecast is None else torch.tensor(forecast["q_hat"], dtype=torch.float32, device=d)
        fc_comp = comp_p * ln(fc_noise, n, 24)
        if forecast is not None:
            fc_vol = fc_vol / fc_vol.mean(1, keepdim=True); fc_q = fc_q / fc_q.mean(1, keepdim=True)
        cpc_e, vpc, cvr_e = S["cpc_e"][idx], S["value_per_conv"][idx], S["cvr_e"][idx]
        B_ref = S["spend_ref"][idx]
        V_day = B_ref / cpc_e / 0.5                                              # potential clicks/day at full win
        x = lambda t: _expand(t, T)
        vol_real = x(vol_p) * ln(0.10, n, 1) * ln(0.08, n, T)
        q_real = x(cvr_p) * ln(0.08, n, T) * cvr_e[:, None]
        comp_real = x(comp_p) * ln(0.05, n, T)
        # surges
        surge = torch.ones(n, T, device=d)
        onset = rnd(n, T) < self.surge_prob
        mag = 1.5 + rnd(n, T)
        dur = (4 + (rnd(n, T) * 7)).long()
        for t in range(T):
            m = onset[:, t]
            if m.any():
                end = (t + dur[:, t]).clamp(max=T)
                for j in torch.nonzero(m).flatten().tolist():
                    surge[j, t:int(end[j])] = torch.maximum(surge[j, t:int(end[j])], mag[j, t])
        if stress:                                                                # forced 6-10am competitor spike
            surge[:, 24:40] = torch.maximum(surge[:, 24:40], torch.full((n, 16), 2.5, device=d))
        if stress_frac > 0:                                                       # domain randomisation: long CPC-spike windows
            sel = rnd(n) < stress_frac
            start = (16 + rnd(n) * 40).long(); length = (8 + rnd(n) * 12).long(); mag2 = 1.8 + rnd(n)
            tg = torch.arange(T, device=d)[None]
            win = (tg >= start[:, None]) & (tg < (start + length)[:, None]) & sel[:, None]
            surge = torch.where(win, torch.maximum(surge, mag2[:, None].expand(n, T)), surge)
        m_real = comp_real * surge * ln(0.05, n, T)
        # forecast arrays (per-step)
        fc_V = V_day[:, None] * x(fc_vol) / T * 1.0 / x(fc_vol).mean(1, keepdim=True) * 1.0
        fc_m = x(fc_comp)
        fc_w = self._win(torch.ones(n, T, device=d), fc_m)
        fc_cpc = cpc_e[:, None] * fc_m * (0.7 + 0.3 * fc_w)
        fc_spend_nat = fc_V * fc_w * fc_cpc
        fc_opp = fc_V * fc_w * x(fc_q)                                            # opportunity ~ expected conversions
        B = (B_ref * (budget if budget is not None else (budget_range[0] + (budget_range[1] - budget_range[0]) * rnd(n))))
        if budget is not None and torch.is_tensor(budget): B = budget.to(d)
        V = V_day[:, None] * vol_real / T / vol_real.mean(1, keepdim=True)
        w_opp = fc_opp / fc_opp.sum(1, keepdim=True)
        S_star = torch.cumsum(w_opp, 1) * B[:, None]
        return dict(n=n, idx=idx, ch=ch, B=B, V=V, q=q_real, m=m_real, surge=surge, cpc_e=cpc_e, vpc=vpc,
                    fc_cpc=fc_cpc, fc_spend_nat=fc_spend_nat, fc_opp=fc_opp, S_star=S_star, w_opp=w_opp,
                    V_day=V_day, roas_nat=(cvr_e * vpc / cpc_e).clamp_min(1e-3))

    @staticmethod
    def _win(a, m):
        return a ** K_WIN / (a ** K_WIN + (KAPPA * m) ** K_WIN)

    # ------------------------------------------------------------ dynamics
    def reset(self, scn, clamp_slew=True):
        self.s = scn; n = scn["n"]; d = self.dev
        self.t = 0
        self.cum = torch.zeros(n, device=d)
        self.val_cum = torch.zeros(n, device=d)
        self.buf = torch.zeros(n, self.delay + 1, device=d)
        self.prev_alpha = torch.full((n,), 1.0, device=d)
        self.last_w = torch.full((n,), 0.5, device=d)
        self.last_cpc_ratio = torch.ones(n, device=d)
        self.exhaust_step = torch.full((n,), -1, device=d, dtype=torch.long)
        self.nat_suffix = torch.flip(torch.cumsum(torch.flip(scn["fc_spend_nat"], [1]), 1), [1])
        self.opp_suffix = torch.flip(torch.cumsum(torch.flip(scn["w_opp"], [1]), 1), [1])
        self.clamp_slew = clamp_slew
        self.spend_cum_hist = []
        return self.obs()

    def obs(self):
        s, t, T = self.s, min(self.t, self.T - 1), self.T
        B = s["B"]
        err = (self.cum - s["S_star"][:, t - 1 if t > 0 else 0] * (1 if t > 0 else 0)) / B
        rem = (B - self.cum).clamp_min(1e-6)
        press = torch.log((self.nat_suffix[:, t] / rem).clamp(0.2, 5.0))
        return torch.stack([
            torch.full_like(B, 1 - self.t / T),                                    # time_remaining
            (rem / B),                                                             # budget_remaining
            err.clamp(-1, 1) * 5,                                                  # cumulative spend error (x5 scale)
            self.last_w,                                                           # current win rate
            self.opp_suffix[:, t],                                                 # remaining conversion opportunity
            (self.prev_alpha - 1.0),                                               # previous multiplier
            (self.last_cpc_ratio - 1.0).clamp(-1, 3),                              # live/forecast CPC ratio
            press,                                                                 # forecast pacing pressure
            torch.sin(torch.full_like(B, 2 * np.pi * self.t / T)),
        ], 1)

    def step(self, alpha, pause=None):
        s, t, d = self.s, self.t, self.dev
        a = alpha.clamp(self.a_lo, self.a_hi) if self.a_hi else alpha
        if self.clamp_slew:
            a = slew_clamp(a, self.prev_alpha, self.slew, self.a_lo, self.a_hi)
        alpha_exec = a
        m = s["m"][:, t]
        w = self._win(alpha_exec, m)
        if pause is not None:
            w = torch.where(pause, torch.zeros_like(w), w)                    # circuit breaker: bids paused
        cpc = s["cpc_e"] * m * (0.7 + 0.3 * w)
        clicks = s["V"][:, t] * w
        spend = clicks * cpc
        cap = self.cap_mult * s["B"] - self.cum
        scale = torch.where(spend > cap, (cap / spend.clamp_min(1e-9)).clamp_min(0), torch.ones_like(spend))
        spend, clicks = spend * scale, clicks * scale
        conv_val = clicks * s["q"][:, t] * s["vpc"]
        self.buf[:, self.delay] += conv_val
        realised = self.buf[:, 0].clone()
        self.buf = torch.cat([self.buf[:, 1:], torch.zeros_like(self.buf[:, :1])], 1)
        last = (t == self.T - 1)
        if last:
            realised = realised + self.buf.sum(1); self.buf.zero_()
        self.cum = self.cum + spend
        hit = (self.cum >= 0.99 * s["B"]) & (self.exhaust_step < 0)
        self.exhaust_step = torch.where(hit, torch.full_like(self.exhaust_step, t), self.exhaust_step)
        err = (self.cum - s["S_star"][:, t]) / s["B"]
        # value (normalised so a full day ~10) minus a small trajectory-tracking penalty
        # training reward uses the click-time *attributed* value (delay-free credit assignment); reported value is the delayed, realised one
        reward = 10.0 * conv_val / (s["B"] * s["roas_nat"]) - 0.2 * err.abs()
        self.val_cum = self.val_cum + realised
        self.prev_alpha = alpha_exec
        self.last_w = torch.where(scale > 0, w, torch.zeros_like(w))
        self.last_cpc_ratio = cpc / s["fc_cpc"][:, t].clamp_min(1e-9)
        info = dict(spend=spend, clicks=clicks, cpc=cpc, win=w, alpha=alpha_exec, value=realised, cum=self.cum.clone(),
                    cpc_fc=s["fc_cpc"][:, t], conv_value_click=conv_val)
        self.t += 1
        done = self.t >= self.T
        return self.obs(), reward, done, info

    # ------------------------------------------------------------ final metrics
    def metrics(self):
        s = self.s
        util = (self.cum / s["B"]).clamp(max=1.5)
        early = (self.exhaust_step >= 0) & (self.exhaust_step < int(self.early_frac * self.T))
        return dict(value=self.val_cum, spend=self.cum, util=util, early=early.float(),
                    roas=self.val_cum / self.cum.clamp_min(1e-9))


class PacingGymEnv(gym.Env):
    """Single-episode Gymnasium wrapper around the vectorised core (n=1)."""
    metadata = {"render_modes": []}

    def __init__(self, cfg, stats, profiles, device="cpu", stress=False, seed=0):
        self.core = VecAuctionEnv(cfg, torch.device(device)); self.stats, self.profiles, self.stress = stats, profiles, stress
        self.gen = torch.Generator(device=device); self.gen.manual_seed(seed)
        self.observation_space = spaces.Box(-5, 5, (OBS_DIM,), np.float32)
        self.action_space = spaces.Box(cfg["env"]["alpha_min"], cfg["env"]["alpha_max"], (1,), np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None: self.gen.manual_seed(seed)
        scn = self.core.make_scenarios(self.stats, self.profiles, 1, self.gen, stress=self.stress)
        return self.core.reset(scn)[0].cpu().numpy().astype(np.float32), {}

    def step(self, action):
        a = torch.tensor([float(np.asarray(action).ravel()[0])], device=self.core.dev)
        o, r, done, info = self.core.step(a)
        return o[0].cpu().numpy().astype(np.float32), float(r[0]), bool(done), False, {k: float(v[0]) for k, v in info.items()}
