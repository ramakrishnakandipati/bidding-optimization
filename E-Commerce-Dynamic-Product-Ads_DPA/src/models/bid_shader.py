"""First-price bid shading and POAS-constrained CPM calculation.

    Expected Profit   = pCTCVR * predicted net basket margin
    Max Profitable CPM = Expected Profit * 1000 / Target_POAS
    Shaded bid        = argmax_{floor <= b <= MaxCPM} (ProfitCPM - b) * W(b)
                        ProfitCPM = Expected Profit * 1000 (value of the impression), W(b) = P(market price <= b);
                        the POAS target enters as the hard ceiling b <= MaxCPM

W(b) is a log-normal censored-price regression fitted per request context:
    ln(market) = beta . [1, ex_beta, ex_gamma, ln(pCTCVR), ln(price), ln(floor)] + sigma * eps
Lost auctions reveal the clearing price (exact observation); won auctions only reveal
market < our bid (interval/left-censored observation).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ..utils.gpu_utils import SEED
from ..utils.logger import get_logger

log = get_logger("dpa.shader")
SQRT2 = 2.0 ** 0.5


def expected_profit(pctcvr, net_basket_margin):
    return pctcvr * net_basket_margin


def max_profitable_cpm(expected_profit_, target_poas: float):
    """Max CPM (cost per 1000 impressions) at which expected POAS >= target."""
    return expected_profit_ * 1000.0 / target_poas


def _design(exchange, pctcvr, price, floor):
    exchange = np.asarray(exchange)
    pctcvr, price, floor = (np.asarray(a, dtype=np.float64) for a in (pctcvr, price, floor))
    lp, lpr = np.log(np.maximum(pctcvr, 1e-6)), np.log(np.maximum(price, 1e-3))
    return np.stack([np.ones_like(pctcvr), (exchange == 1) * 1.0, (exchange == 2) * 1.0, lp, lpr,
                     np.log(np.maximum(floor, 1e-3)), lp ** 2, lpr ** 2, lp * lpr], axis=1)


class BidShader:
    def __init__(self, bid_grid_points: int = 200, max_cpm_cap: float = 400.0):
        self.G = bid_grid_points
        self.cap = max_cpm_cap
        self.beta = np.zeros(1)
        self.sigma = 0.3
        self.fit_info: dict = {}

    # ---------------------------------------------------------------- fitting (censored MLE)
    def fit(self, exchange, pctcvr, price, floor, logged_bid, won, observed_market, device=None) -> "BidShader":
        device = device or torch.device("cpu")
        X = torch.tensor(_design(exchange, pctcvr, price, floor), dtype=torch.float64, device=device)
        lb = torch.log(torch.tensor(np.maximum(logged_bid, 1e-3), dtype=torch.float64, device=device))
        won_t = torch.tensor(won.astype(bool), device=device)
        lm = torch.log(torch.tensor(np.nan_to_num(np.maximum(observed_market, 1e-3), nan=1.0), dtype=torch.float64, device=device))
        torch.manual_seed(SEED)
        K = X.shape[1]
        theta = torch.zeros(K + 1, dtype=torch.float64, device=device, requires_grad=True)
        with torch.no_grad():
            theta[3] = 1.0
            theta[4] = 1.0
            theta[K] = np.log(0.4)
        opt = torch.optim.LBFGS([theta], lr=0.8, max_iter=200, line_search_fn="strong_wolfe")

        def nll():
            opt.zero_grad()
            mu = X @ theta[:K]
            sig = torch.exp(theta[K])
            # exact observation of the clearing price on lost auctions
            z_l = (lm - mu) / sig
            ll_exact = -theta[K] - 0.5 * z_l ** 2
            # censored: P(market < bid) on won auctions
            z_w = (lb - mu) / sig
            ll_cens = torch.special.log_ndtr(z_w)
            loss = -(torch.where(won_t, ll_cens, ll_exact)).mean()
            loss.backward()
            return loss

        opt.step(nll)
        self.beta = theta[:K].detach().cpu().numpy()
        self.sigma = float(torch.exp(theta[K]).item())
        mu = X.detach().cpu().numpy() @ self.beta
        self.fit_info = {"sigma": self.sigma, "beta": self.beta.tolist(), "final_nll": float(nll().item()),
                         "n": int(len(mu)), "censored_frac": float(won.mean())}
        log.info("win-rate model fitted: %s", self.fit_info)
        return self

    # ---------------------------------------------------------------- inference
    def market_mu(self, exchange, pctcvr, price, floor):
        return _design(exchange, pctcvr, price, floor) @ self.beta

    def win_prob(self, bid, exchange, pctcvr, price, floor):
        mu = self.market_mu(exchange, pctcvr, price, floor)
        from scipy.stats import norm
        w = norm.cdf((np.log(np.maximum(bid, 1e-3)) - mu) / self.sigma)
        return np.where(bid >= floor, w, 0.0)

    def shade(self, max_cpm, value_cpm, floor, exchange, pctcvr, price, device=None):
        """Vectorised grid search of argmax_b (value_cpm - b) * W(b) over b in [floor, max_cpm] on ``device`` (CUDA).

        Returns (shaded_bid, win_prob, expected_surplus). Rows with max_cpm <= floor get bid 0."""
        device = device or torch.device("cpu")
        mc = torch.as_tensor(np.asarray(max_cpm, dtype=np.float32), device=device).clamp(max=self.cap)
        val = torch.as_tensor(np.asarray(value_cpm, dtype=np.float32), device=device)
        fl = torch.as_tensor(np.asarray(floor, dtype=np.float32), device=device)
        mu = torch.as_tensor(self.market_mu(exchange, pctcvr, price, np.asarray(floor, dtype=np.float64)),
                             dtype=torch.float32, device=device)
        grid = torch.linspace(0, 1, self.G, device=device).unsqueeze(0)                   # 1, G
        lo = torch.minimum(fl, mc).unsqueeze(1)
        bids = lo + (mc.unsqueeze(1) - lo) * grid                                          # N, G
        z = (torch.log(bids.clamp_min(1e-3)) - mu.unsqueeze(1)) / self.sigma
        win = 0.5 * (1.0 + torch.erf(z / SQRT2))
        win = torch.where(bids >= fl.unsqueeze(1) - 1e-6, win, torch.zeros_like(win))
        surplus = (val.unsqueeze(1) - bids) * win
        best = surplus.argmax(dim=1, keepdim=True)
        b = bids.gather(1, best).squeeze(1)
        w = win.gather(1, best).squeeze(1)
        s = surplus.gather(1, best).squeeze(1)
        ok = mc > fl
        b = torch.where(ok, b, torch.zeros_like(b))
        s = torch.where(ok, s, torch.zeros_like(s))
        return b.cpu().numpy(), w.cpu().numpy(), s.cpu().numpy()

    def standard_bid(self, rev_cpm, roas_target: float):
        """Standard DPA: value-based revenue bid rev_cpm / ROAS, no shading."""
        return np.minimum(np.asarray(rev_cpm) / roas_target, self.cap)

    # ---------------------------------------------------------------- persistence
    def save(self, path: Path) -> None:
        with open(path, "w") as f:
            json.dump({"beta": self.beta.tolist(), "sigma": self.sigma, "G": self.G, "cap": self.cap, "fit_info": self.fit_info}, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "BidShader":
        with open(path) as f:
            d = json.load(f)
        s = cls(d["G"], d["cap"])
        s.beta, s.sigma, s.fit_info = np.array(d["beta"]), d["sigma"], d.get("fit_info", {})
        return s
