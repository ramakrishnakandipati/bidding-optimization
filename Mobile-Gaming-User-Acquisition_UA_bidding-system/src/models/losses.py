"""ZILLN (Zero-Inflated Log-Normal) NLL and ESMM entire-space losses."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

EPS = 1e-6
SIGMA_EPS = 0.05
LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def zilln_params(z_pay: torch.Tensor, mu: torch.Tensor, z_sigma: torch.Tensor):
    """Return (p_pay, mu, sigma) with sigma = softplus(z_sigma) + eps."""
    return torch.sigmoid(z_pay), mu, F.softplus(z_sigma) + SIGMA_EPS


def zilln_nll(z_pay: torch.Tensor, mu: torch.Tensor, z_sigma: torch.Tensor, y: torch.Tensor,
              weight: torch.Tensor | None = None) -> torch.Tensor:
    """Exact ZILLN negative log-likelihood.

    y == 0 : -log(1 - p)
    y  > 0 : -[log p + log LogNormal(y; mu, sigma)] = -[log p - log y - log sigma - 0.5 log 2pi - (log y - mu)^2 / (2 sigma^2)]
    Returns the weighted mean over rows with weight > 0 (rows with weight 0 are ignored).
    """
    z_pay, mu, z_sigma, y = z_pay.float(), mu.float(), z_sigma.float(), y.float()
    sigma = F.softplus(z_sigma) + SIGMA_EPS
    pay = y > 0
    ly = torch.log(y.clamp_min(EPS))
    ll_pos = F.logsigmoid(z_pay) - ly - torch.log(sigma) - LOG_SQRT_2PI - 0.5 * ((ly - mu) / sigma) ** 2
    ll_zero = F.logsigmoid(-z_pay)
    nll = -torch.where(pay, ll_pos, ll_zero)
    if weight is None:
        return nll.mean()
    return (nll * weight).sum() / weight.sum().clamp_min(1e-6)


def esmm_loss(z_ctr: torch.Tensor, z_cti: torch.Tensor, clicked: torch.Tensor, installed: torch.Tensor,
              w_ctr: float = 1.0, w_ipm: float = 1.0) -> tuple[torch.Tensor, dict]:
    """ESMM: pCTR trained on clicks, pIPM = pCTR * pCTI trained on installs, both over the ENTIRE impression space."""
    z_ctr, z_cti = z_ctr.float(), z_cti.float()
    pctr, pcti = torch.sigmoid(z_ctr), torch.sigmoid(z_cti)
    pipm = (pctr * pcti).clamp(EPS, 1 - EPS)
    l_ctr = F.binary_cross_entropy_with_logits(z_ctr, clicked.float())
    l_ipm = F.binary_cross_entropy(pipm, installed.float())
    return w_ctr * l_ctr + w_ipm * l_ipm, {"l_ctr": l_ctr.detach(), "l_ipm": l_ipm.detach()}


def expected_ltv(p_pay: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor, p_iaa: torch.Tensor) -> torch.Tensor:
    """pLTV(x) = p_pay * exp(mu + sigma^2/2) + pIAA (exponent clamped for numeric safety)."""
    expo = (mu + 0.5 * sigma ** 2).clamp(max=10.0)
    return p_pay * torch.exp(expo) + p_iaa
