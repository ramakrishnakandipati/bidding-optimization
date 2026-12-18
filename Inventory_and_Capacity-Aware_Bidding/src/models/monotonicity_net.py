"""PyTorch monotonicity-constrained pCVR network.

logit(pCVR) = f_free(context) + g_mono(price_gap, rank, !leader)
g_mono has strictly non-positive effect of price disadvantage: all weights on the
disadvantage inputs are positive (softplus) and the outer sign is negative, with
strictly increasing activations => pCVR strictly decreases as the price gap grows.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.gpu_utils import OUT, get_device, set_seed
from ..utils.logger import get_logger
from .parity_pcvr_xgb import expected_calibration_error, clf_metrics

log = get_logger("monotone")

CTX = ["load_factor", "days_to_expiration", "remaining_units", "total_capacity", "is_hospitality", "unit_net_margin"]


def ctx_matrix(df: pd.DataFrame) -> np.ndarray:
    hosp = (np.asarray(df["vertical"]) == "hospitality_room").astype(float) if "vertical" in df else df["is_hospitality"]
    cols = [df["load_factor"], df["days_to_expiration"] / 90.0, np.log1p(df["remaining_units"]),
            np.log1p(df["total_capacity"]), hosp, np.log1p(df["unit_net_margin"])]
    return np.column_stack([np.asarray(c, np.float32) for c in cols])


def disadv_matrix(df: pd.DataFrame) -> np.ndarray:
    """Inputs where larger => worse for us: gap (scaled), rank-1, 1-leader."""
    return np.column_stack([np.asarray(df["price_gap_pct"], np.float32) * 10.0,
                            (np.asarray(df["auction_price_rank"], np.float32) - 1.0) / 4.0,
                            1.0 - np.asarray(df["is_price_leader"], np.float32)])


class MonotonePCVRNet(nn.Module):
    def __init__(self, n_ctx=len(CTX), hidden=32, k=32):
        super().__init__()
        self.free = nn.Sequential(nn.Linear(n_ctx, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.w_raw = nn.Parameter(torch.randn(3, k) * 0.3); self.b = nn.Parameter(torch.linspace(-4.0, 1.0, k))
        self.a_raw = nn.Parameter(torch.zeros(k)); self.bias = nn.Parameter(torch.tensor(-2.0))
        self.register_buffer("c_mean", torch.zeros(n_ctx)); self.register_buffer("c_std", torch.ones(n_ctx))
        with torch.no_grad():
            self.w_raw[0].fill_(0.5)   # gap pathway starts strong

    def mono(self, u):                          # u: (N,3) larger = worse
        w = F.softplus(self.w_raw) + 1e-3        # >0
        a = F.softplus(self.a_raw) + 1e-3        # >0
        return -(F.softplus(u @ w + self.b) * a).sum(1)

    def forward(self, ctx, u):
        return self.free((ctx - self.c_mean) / self.c_std).squeeze(-1) + self.mono(u) + self.bias

    def gap_only_strict(self, u):
        return self.mono(u)


class MonotoneCVR:
    def __init__(self, cfg, device=None):
        self.cfg = cfg; self.device = device or get_device(); self.net = MonotonePCVRNet(hidden=cfg["monotone_net"]["hidden"]).to(self.device)
        self.metrics = {}

    def _t(self, df):
        return (torch.tensor(ctx_matrix(df), device=self.device), torch.tensor(disadv_matrix(df), device=self.device))

    def fit(self, train, val):
        mc = self.cfg["monotone_net"]; set_seed(self.cfg["seed"])
        tr = train[train.clicked == 1]; va = val[val.clicked == 1]
        C, U = self._t(tr); y = torch.tensor(tr.converted.values, dtype=torch.float32, device=self.device)
        Cv, Uv = self._t(va); yv = torch.tensor(va.converted.values, dtype=torch.float32, device=self.device)
        self.net.c_mean.copy_(C.mean(0)); self.net.c_std.copy_(C.std(0) + 1e-6)
        opt = torch.optim.AdamW(self.net.parameters(), lr=mc["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, mc["epochs"]); best, state = 9, None
        for ep in range(mc["epochs"]):
            self.net.train(); perm = torch.randperm(len(C), device=self.device)
            for i in range(0, len(C), 256):
                ix = perm[i:i + 256]
                loss = F.binary_cross_entropy_with_logits(self.net(C[ix], U[ix]), y[ix])
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step(); self.net.eval()
            with torch.no_grad():
                vl = F.binary_cross_entropy_with_logits(self.net(Cv, Uv), yv).item()
            if vl < best: best, state = vl, {k: v.clone() for k, v in self.net.state_dict().items()}
            if ep % 10 == 0 or ep == mc["epochs"] - 1: log.info("monotone epoch %d val logloss %.4f", ep, vl)
        self.net.load_state_dict(state); self.net.eval()
        p = self.predict_logit_df(va).sigmoid().cpu().numpy()
        self.metrics = clf_metrics(va.converted.values, p); self.metrics["device"] = str(self.device)
        log.info("monotone metrics %s", {k: round(v, 4) for k, v in self.metrics.items() if isinstance(v, float)})
        return self.metrics

    @torch.no_grad()
    def predict_logit_df(self, df):
        C, U = self._t(df); return self.net(C, U)

    @torch.no_grad()
    def predict_logit(self, ctx, u):
        return self.net(ctx.to(self.device), u.to(self.device))

    def save(self, path=None):
        torch.save({"state": self.net.state_dict(), "hidden": self.cfg["monotone_net"]["hidden"]}, path or OUT / "models" / "monotone_pcvr.pt")

    @classmethod
    def load(cls, cfg, path=None, device=None):
        o = cls(cfg, device); ck = torch.load(path or OUT / "models" / "monotone_pcvr.pt", map_location=o.device, weights_only=True)
        o.net.load_state_dict(ck["state"]); o.net.eval(); return o
