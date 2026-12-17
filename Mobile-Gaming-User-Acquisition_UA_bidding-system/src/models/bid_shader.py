"""Stage 3: GPU censored log-normal survival model F(b|x), exact grid surplus maximisation, PID pacer."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..data.features import CAT_COLS, CONT_COLS

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


class CensoredSurvivalNet(nn.Module):
    """clearing price c | x ~ LogNormal(mu(x), sigma(x)); trained on won (exact) + lost (right-censored) rows."""

    def __init__(self, cardinalities: list[int], n_cont: int = len(CONT_COLS), emb_dim: int = 8, hidden: int = 128) -> None:
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, emb_dim, padding_idx=0) for c in cardinalities])
        d = emb_dim * len(cardinalities) + n_cont
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        self.register_buffer("mu0", torch.tensor(3.0))

    def forward(self, cat, cont):
        x = torch.cat([e(cat[:, i]) for i, e in enumerate(self.embs)] + [cont], 1)
        o = self.net(x).float()
        return o[:, 0] + self.mu0, torch.nn.functional.softplus(o[:, 1]) + 0.05


def censored_lognormal_nll(mu, sigma, c_obs, won):
    """won: -log pdf(c) ; lost (c_obs = bid, true price > bid): -log(1 - F(bid))."""
    lc = torch.log(c_obs.clamp_min(1e-4))
    z = (lc - mu) / sigma
    ll_won = -0.5 * z ** 2 - torch.log(sigma) - LOG_SQRT_2PI - lc
    ll_lost = torch.special.log_ndtr(-z)
    return -(torch.where(won > 0, ll_won, ll_lost)).mean()


def lognormal_cdf(b: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """F(b|x) = Phi((ln b - mu)/sigma). Broadcasts b over (N,G) or (N,)."""
    return 0.5 * torch.erfc(-(torch.log(b.clamp_min(1e-6)) - mu) / (sigma * 1.4142135623730951))


@torch.no_grad()
def optimal_shaded_bid(mu, sigma, ev, floor, grid_points: int = 128, return_curve: bool = False) -> dict:
    """b* = argmax_{b in [floor, EV]} (EV - b) * F(b|x), fully vectorised on the GPU.

    A (N, G) grid of candidate bids is evaluated at once. Impressions with EV <= floor get bid 0 (NO_BID).
    """
    mu, sigma, ev, floor = mu.float(), sigma.float(), ev.float(), floor.float()
    t = torch.linspace(0.0, 1.0, grid_points, device=ev.device).unsqueeze(0)
    span = (ev - floor).clamp_min(0.0).unsqueeze(1)
    grid = floor.unsqueeze(1) + t * span                                    # N,G
    cdf = lognormal_cdf(grid, mu.unsqueeze(1), sigma.unsqueeze(1))
    surplus = (ev.unsqueeze(1) - grid) * cdf
    best = surplus.argmax(1)
    ar = torch.arange(ev.shape[0], device=ev.device)
    ok = ev > floor
    out = {"bid": torch.where(ok, grid[ar, best], torch.zeros_like(ev)),
           "win_prob": torch.where(ok, cdf[ar, best], torch.zeros_like(ev)),
           "surplus": torch.where(ok, surplus[ar, best], torch.zeros_like(ev)), "bid_ok": ok}
    if return_curve:
        out["grid"], out["cdf"], out["surplus_curve"] = grid, cdf, surplus
    return out


class PIDPacer:
    """PID budget pacing: lambda_t scales shaded bids so cumulative spend tracks the target spend curve."""

    def __init__(self, kp: float = 0.9, ki: float = 0.25, kd: float = 0.05, lam_min: float = 0.3, lam_max: float = 2.0,
                 integral_clamp: float = 2.0) -> None:
        self.kp, self.ki, self.kd, self.lo, self.hi, self.iclamp = kp, ki, kd, lam_min, lam_max, integral_clamp
        self.reset()

    def reset(self) -> None:
        self.integral, self.prev_err, self.lam = 0.0, 0.0, 1.0

    def step(self, spent: float, target_spent: float, budget: float) -> float:
        """Positive error = under-spending -> raise lambda. Anti-windup via integral clamp."""
        err = (target_spent - spent) / max(budget, 1e-9) * 10.0 / 2.0
        self.integral = max(-self.iclamp, min(self.iclamp, self.integral + err))
        d = err - self.prev_err
        self.prev_err = err
        self.lam = max(self.lo, min(self.hi, 1.0 + self.kp * err + self.ki * self.integral + self.kd * d))
        return self.lam
