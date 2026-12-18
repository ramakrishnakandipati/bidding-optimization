"""GPU organic-demand model (Negative-Binomial) + vectorised sell-out probability and shadow price."""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..utils.gpu_utils import OUT, get_device, set_seed
from ..utils.logger import get_logger

log = get_logger("shadow")

DEMAND_FEATURES = ["days_to_expiration", "load_factor", "remaining_units", "total_capacity", "pickup_last_7d",
                   "historical_avg_pickup", "organic_demand_forecast", "is_hospitality"]


def demand_matrix(df: pd.DataFrame) -> np.ndarray:
    d = df
    hosp = (np.asarray(d["vertical"]) == "hospitality_room").astype(float) if "vertical" in d else d["is_hospitality"]
    n = len(d["load_factor"])
    cols = [d["days_to_expiration"] / 90.0, d["load_factor"], np.log1p(d["remaining_units"]),
            np.log1p(d["total_capacity"]), np.log1p(d["pickup_last_7d"]), np.log1p(d["historical_avg_pickup"]),
            np.log1p(d["organic_demand_forecast"]), hosp]
    return np.column_stack([np.broadcast_to(np.asarray(c, dtype=np.float32), (n,)) for c in cols])


class NBDemandNet(nn.Module):
    """Predicts mean mu and dispersion alpha (Var = mu + alpha mu^2) of remaining organic demand."""
    def __init__(self, n_in=len(DEMAND_FEATURES), hidden=64):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.mu = nn.Linear(hidden, 1); self.alpha = nn.Linear(hidden, 1)
        for lin, b in ((self.mu, 0.0), (self.alpha, -1.0)):      # start at mu = forecast, alpha ~ 0.3
            nn.init.zeros_(lin.weight); nn.init.constant_(lin.bias, b)
        self.register_buffer("x_mean", torch.zeros(n_in)); self.register_buffer("x_std", torch.ones(n_in))

    def forward(self, x):
        h = self.body((x - self.x_mean) / self.x_std)
        forecast = torch.expm1(x[:, 6]).clamp(min=0.0)                    # column 6 = log1p(forecast)
        mu = (forecast + 0.25) * torch.exp(self.mu(h).squeeze(-1).clamp(-3, 3))
        alpha = nn.functional.softplus(self.alpha(h)).squeeze(-1) + 1e-2
        return mu, alpha


def nb_logpmf(k, mu, alpha):
    r = 1.0 / alpha
    return (torch.lgamma(k + r) - torch.lgamma(r) - torch.lgamma(k + 1.0)
            + r * torch.log(r / (r + mu)) + k * torch.log(mu / (r + mu)))


def nb_nll(k, mu, alpha):
    return -nb_logpmf(k, mu, alpha).mean()


@torch.no_grad()
def nb_cdf_lt(k: torch.Tensor, mu: torch.Tensor, alpha: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """P(D < k) for D ~ NB(mu, alpha), exact via log-space PMF sum on GPU (float64). k integer-valued tensor."""
    k = k.to(torch.float64).clamp(min=0); mu = mu.to(torch.float64); alpha = alpha.to(torch.float64)
    out = torch.empty_like(k)
    kmax = int(k.max().item()) if k.numel() else 0
    if kmax == 0:
        return out.zero_()
    for s in range(0, k.numel(), chunk):
        kk, m, a = k[s:s + chunk], mu[s:s + chunk], alpha[s:s + chunk]
        j = torch.arange(0, int(kk.max().item()), device=k.device, dtype=torch.float64)[None, :]
        pm = nb_logpmf(j, m[:, None], a[:, None]).exp()
        out[s:s + chunk] = (pm * (j < kk[:, None])).sum(1)
    return out.clamp(0.0, 1.0)


def sellout_prob(mu, alpha, remaining, safety) -> torch.Tensor:
    """P(D_organic >= remaining - safety_stock).  remaining/safety are unit counts."""
    thresh = torch.clamp(torch.as_tensor(remaining, device=mu.device, dtype=torch.float64)
                         - torch.as_tensor(safety, device=mu.device, dtype=torch.float64), min=0.0)
    return (1.0 - nb_cdf_lt(thresh, mu, alpha)).clamp(0.0, 1.0)


def shadow_price(p_sellout, expected_value_organic):
    """lambda_t = P(sellout) * E[V_organic]."""
    return p_sellout * expected_value_organic


@torch.no_grad()
def protection_level(mu, alpha, ratio, max_units: int = 2000) -> torch.Tensor:
    """EMSRa-style protection: smallest y with P(D >= y) <= ratio (units to hold back for organic demand)."""
    mu = mu.to(torch.float64); alpha = alpha.to(torch.float64); ratio = torch.as_tensor(ratio, dtype=torch.float64, device=mu.device)
    hi = int(min(max_units, torch.ceil(mu.max() * 3 + 50).item()))
    j = torch.arange(0, hi + 1, device=mu.device, dtype=torch.float64)[None, :]
    pm = nb_logpmf(j, mu[:, None], alpha[:, None]).exp()
    sf = 1.0 - (torch.cumsum(pm, 1) - pm)               # P(D >= j)
    ok = sf <= ratio.reshape(-1, 1) if ratio.ndim else sf <= ratio
    return ok.to(torch.int64).argmax(1).to(torch.float64)


class ShadowPriceEngine:
    def __init__(self, cfg: dict, device: torch.device | None = None):
        self.cfg = cfg; self.device = device or get_device()
        self.net = NBDemandNet(hidden=cfg["shadow"]["hidden"]).to(self.device)
        self.metrics: dict = {}

    def fit(self, train: pd.DataFrame, val: pd.DataFrame):
        sc = self.cfg["shadow"]; set_seed(self.cfg["seed"])
        X = torch.tensor(demand_matrix(train), device=self.device); y = torch.tensor(train["organic_demand_future"].values, dtype=torch.float32, device=self.device)
        Xv = torch.tensor(demand_matrix(val), device=self.device); yv = torch.tensor(val["organic_demand_future"].values, dtype=torch.float32, device=self.device)
        self.net.x_mean.copy_(X.mean(0)); self.net.x_std.copy_(X.std(0) + 1e-6)
        opt = torch.optim.AdamW(self.net.parameters(), lr=sc["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, sc["epochs"])
        best, best_state = 1e9, None
        for ep in range(sc["epochs"]):
            self.net.train(); perm = torch.randperm(len(X), device=self.device)
            for i in range(0, len(X), sc["batch_size"]):
                idx = perm[i:i + sc["batch_size"]]
                mu, a = self.net(X[idx]); loss = nb_nll(y[idx], mu, a)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.net.parameters(), 5.0); opt.step()
            sched.step(); self.net.eval()
            with torch.no_grad():
                mv, av = self.net(Xv); vl = nb_nll(yv, mv, av).item()
            if vl < best:
                best = vl; best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            if ep % 10 == 0 or ep == sc["epochs"] - 1:
                log.info("shadow epoch %d  val NB-NLL %.4f", ep, vl)
        self.net.load_state_dict(best_state); self.net.eval()
        with torch.no_grad():
            mv, av = self.net(Xv)
        mae = (mv - yv).abs().mean().item()
        # sell-out probability quality vs. realised flag
        rem = torch.tensor(val["remaining_units"].values, device=self.device)
        ps = sellout_prob(mv, av, rem, 0.0).cpu().numpy()
        from sklearn.metrics import roc_auc_score, brier_score_loss
        flag = val["organic_sellout"].values
        self.metrics = {"val_nb_nll": best, "demand_mae": mae, "baseline_mae_forecast": float(np.abs(val["organic_demand_forecast"].values - val["organic_demand_future"].values).mean()),
                        "sellout_auc": float(roc_auc_score(flag, ps)), "sellout_brier": float(brier_score_loss(flag, ps)),
                        "device": str(self.device)}
        log.info("shadow metrics %s", self.metrics)
        return self.metrics

    @torch.no_grad()
    def predict(self, df: pd.DataFrame):
        x = torch.tensor(demand_matrix(df), device=self.device)
        return self.net(x)

    @torch.no_grad()
    def predict_tensor(self, x: torch.Tensor):
        return self.net(x.to(self.device))

    def save(self, path=None):
        path = path or OUT / "models" / "demand_shadow_price.pt"
        torch.save({"state": self.net.state_dict(), "hidden": self.cfg["shadow"]["hidden"], "features": DEMAND_FEATURES}, path)
        return path

    @classmethod
    def load(cls, cfg, path=None, device=None):
        path = path or OUT / "models" / "demand_shadow_price.pt"
        eng = cls(cfg, device); ck = torch.load(path, map_location=eng.device, weights_only=True)
        eng.net.load_state_dict(ck["state"]); eng.net.eval(); return eng
