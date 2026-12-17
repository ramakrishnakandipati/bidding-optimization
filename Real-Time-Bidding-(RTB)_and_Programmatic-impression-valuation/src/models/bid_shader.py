"""Censored survival (log-normal) clearing-price model + GPU surplus-maximising bid shader."""
from __future__ import annotations
import math
from statistics import NormalDist
from dataclasses import dataclass
import torch
import torch.nn as nn

from src.models.dcnv2_esmm import FusedEmbedding

SQRT2 = math.sqrt(2.0)
LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def norm_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * torch.erfc(-x / SQRT2)


class ClearingPriceNet(nn.Module):
    """Predicts (mu, sigma) of ln(z) | x, reusing the same categorical/continuous encoding."""

    def __init__(self, cardinalities: list[int], n_cont: int, hidden: tuple[int, ...] = (128, 64), embed_dim: int = 8):
        super().__init__()
        self.embs = FusedEmbedding(cardinalities, embed_dim)
        d = self.embs.out_dim + n_cont
        layers: list[nn.Module] = []
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
            d = h
        self.body = nn.Sequential(*layers)
        self.mu_head = nn.Linear(d, 1)
        self.sig_head = nn.Linear(d, 1)
        nn.init.constant_(self.mu_head.bias, 2.0)
        nn.init.constant_(self.sig_head.bias, math.log(0.4))

    def forward(self, cat: torch.Tensor, cont: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([self.embs(cat), cont], dim=-1)
        h = self.body(x)
        mu = self.mu_head(h).squeeze(-1).float()
        sigma = torch.exp(self.sig_head(h).squeeze(-1).float().clamp(-3.0, 1.0))
        return mu, sigma


def lognormal_logpdf(z: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    lz = torch.log(z.clamp_min(1e-6))
    return -lz - torch.log(sigma) - LOG_SQRT_2PI - 0.5 * ((lz - mu) / sigma) ** 2


def lognormal_log_survival(c: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """log(1 - F(c)) = log Phi(-(ln c - mu)/sigma), numerically stable."""
    return torch.special.log_ndtr(-(torch.log(c.clamp_min(1e-6)) - mu) / sigma)


def censored_nll(mu: torch.Tensor, sigma: torch.Tensor, won: torch.Tensor, price: torch.Tensor,
                 censor: torch.Tensor, has_signal: torch.Tensor | None = None) -> torch.Tensor:
    """Won (or lost-with-min_bid_to_win signal, treated as ~exact observation): -log f(price).
    Lost without signal: -log(1 - F(censor_bid)). `price` holds z (or min_bid_to_win), `censor` the bid."""
    exact = won.bool() if has_signal is None else (won.bool() | has_signal.bool())
    ll_exact = lognormal_logpdf(price, mu, sigma)
    ll_cens = lognormal_log_survival(censor, mu, sigma)
    return -torch.where(exact, ll_exact, ll_cens).mean()


@dataclass
class ShadeResult:
    bid: torch.Tensor
    win_prob: torch.Tensor
    surplus: torch.Tensor
    q10: torch.Tensor
    q50: torch.Tensor
    q90: torch.Tensor


def lognormal_quantile(mu: torch.Tensor, sigma: torch.Tensor, q: float) -> torch.Tensor:
    zq = NormalDist().inv_cdf(q)  # python float: no device sync / tensor creation
    return torch.exp(mu + sigma * zq)


class GPUSurplusOptimizer:
    """b* = argmax_{b in [b_min, v]} (v-b) F(b|mu,sigma), fully batched on tensors.

    Stage 1: coarse grid (log-spaced on [b_min, v]); Stage 2: Newton refinement on the first-order
    condition g(b) = -F(b) + (v-b) f(b) = 0 started from the best grid point (bracket-safe)."""

    def __init__(self, grid_size: int = 128, newton_steps: int = 1):
        self.grid_size = grid_size
        self.newton_steps = newton_steps

    @staticmethod
    def _F(b, mu, sigma):
        return norm_cdf((torch.log(b) - mu) / sigma)

    @staticmethod
    def _f(b, mu, sigma):
        zz = (torch.log(b) - mu) / sigma
        return torch.exp(-0.5 * zz ** 2 - LOG_SQRT_2PI) / (b * sigma)

    @torch.inference_mode()
    def shade(self, v: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor, reserve_floor=0.5,
              max_cap=60.0, alpha=1.0) -> ShadeResult:
        """reserve_floor / max_cap / alpha may be python floats or 0-d tensors (CUDA-graph friendly)."""
        v = v.float().clamp_min(1e-3)
        zero = v * 0.0
        hi = torch.minimum(v, zero + max_cap)
        lo = torch.minimum(torch.clamp(zero + reserve_floor, min=1e-2), hi * 0.999)  # log grid needs lo > 0
        n = self.grid_size
        t = torch.linspace(0, 1, n, device=v.device, dtype=v.dtype)[None, :]
        grid = lo[:, None] * (hi / lo)[:, None] ** t                       # [B, n] log-spaced
        surplus = (v[:, None] - grid) * self._F(grid, mu[:, None], sigma[:, None])
        best = surplus.argmax(dim=1)
        b = grid.gather(1, best[:, None]).squeeze(1)
        for _ in range(self.newton_steps):                                  # Newton on FOC, finite-diff slope
            h = (b * 1e-3).clamp_min(1e-4)
            g = lambda x: -self._F(x, mu, sigma) + (v - x) * self._f(x, mu, sigma)  # noqa: E731
            g0, g1 = g(b), g(b + h)
            step = -g0 * h / (g1 - g0 - 1e-12 * torch.sign(g1 - g0 + 1e-30))
            cand = (b + step).clamp(lo, hi)
            better = (v - cand) * self._F(cand, mu, sigma) >= (v - b) * self._F(b, mu, sigma)
            b = torch.where(better & torch.isfinite(cand), cand, b)
        # business guardrails + shading aggressiveness: alpha=1 -> b*, alpha=0 -> truthful bid v
        b = alpha * b + (1.0 - alpha) * hi
        b = torch.minimum(torch.maximum(b, lo), hi)
        win = self._F(b, mu, sigma)
        return ShadeResult(b, win, (v - b) * win, lognormal_quantile(mu, sigma, 0.1),
                           lognormal_quantile(mu, sigma, 0.5), lognormal_quantile(mu, sigma, 0.9))

    @torch.inference_mode()
    def curves(self, v: float, mu: float, sigma: float, n: int = 300, b_max: float | None = None):
        """Surplus & CDF curves for a single impression (for plots / UI)."""
        dev = torch.device("cpu")
        b = torch.linspace(0.05, b_max or max(v * 1.3, 1.0), n, device=dev, dtype=torch.float32)
        m, s = torch.tensor(mu), torch.tensor(sigma)
        F_ = self._F(b, m, s)
        return b, F_, (v - b).clamp_min(0) * F_
