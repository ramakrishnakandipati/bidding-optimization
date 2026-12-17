"""Censored log-normal survival model for the first-price market clearing price.

c | x ~ LogNormal(mu(x), sigma(x)). Won auctions reveal c exactly (log-density); lost auctions only reveal c > b
(log-survival). The learned CDF is F_win(b|x) = P(c <= b | x) = Phi((ln b - mu)/sigma).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..data.features import CARDINALITIES, CONT_COLS

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
SQRT2 = math.sqrt(2.0)


class CensoredBidShader(nn.Module):
    def __init__(self, emb_dim: int = 8, hidden: int = 96, n_cont: int = len(CONT_COLS), mu0: float = 3.5) -> None:
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, emb_dim, padding_idx=0) for c in CARDINALITIES])
        d = emb_dim * len(CARDINALITIES) + n_cont
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))
        self.register_buffer("mu0", torch.tensor(float(mu0)))

    def forward(self, cat: torch.Tensor, cont: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([e(cat[:, i]) for i, e in enumerate(self.embs)] + [cont], dim=1)
        o = self.net(x).float()
        return o[:, 0] + self.mu0, torch.nn.functional.softplus(o[:, 1]) + 0.05


def censored_lognormal_nll(mu: torch.Tensor, sigma: torch.Tensor, price: torch.Tensor, won: torch.Tensor) -> torch.Tensor:
    """won=1: -log f(z|x);  won=0 (price holds the losing bid b): -log(1 - F(b|x))."""
    lp = torch.log(price.clamp_min(1e-4))
    z = (lp - mu) / sigma
    ll_won = -0.5 * z ** 2 - torch.log(sigma) - LOG_SQRT_2PI - lp
    ll_lost = torch.special.log_ndtr(-z)
    return -(torch.where(won > 0, ll_won, ll_lost)).mean()


def lognormal_cdf(b: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.erfc(-(torch.log(b.clamp_min(1e-6)) - mu) / (sigma * SQRT2))
