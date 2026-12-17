"""DCNv2 + PLE multi-task network: pCTR, pCTI (ESMM), ZILLN LTV heads for D7/D30 (+ pIAA)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.features import CAT_COLS, CONT_COLS, HIGH_CARD
from .losses import SIGMA_EPS, expected_ltv

TASKS = ("ctr", "cti", "ltv")
LTV_OUT = 8   # z_pay7, mu7, zs7, z_pay30, mu30, zs30, iaa7, iaa30


class CrossLayerV2(nn.Module):
    """DCN-V2 cross layer: x_{l+1} = x0 * (W x_l + b) + x_l."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, x0, xl):
        return x0 * self.lin(xl) + xl


def mlp(d_in: int, dims: list[int], act=nn.ReLU, p: float = 0.0) -> nn.Sequential:
    layers, d = [], d_in
    for h in dims:
        layers += [nn.Linear(d, h), act()] + ([nn.Dropout(p)] if p > 0 else [])
        d = h
    return nn.Sequential(*layers)


class PLELayer(nn.Module):
    """One Progressive Layered Extraction level: shared + task-specific experts with per-task gates."""

    def __init__(self, d_in: int, d_out: int, n_tasks: int, n_shared: int, n_task: int, extract_shared: bool, p: float = 0.0) -> None:
        super().__init__()
        self.n_tasks, self.n_shared, self.n_task, self.extract_shared = n_tasks, n_shared, n_task, extract_shared
        self.shared = nn.ModuleList([mlp(d_in, [d_out], p=p) for _ in range(n_shared)])
        self.task = nn.ModuleList([nn.ModuleList([mlp(d_in, [d_out], p=p) for _ in range(n_task)]) for _ in range(n_tasks)])
        self.gates = nn.ModuleList([nn.Linear(d_in, n_task + n_shared) for _ in range(n_tasks)])
        if extract_shared:
            self.shared_gate = nn.Linear(d_in, n_shared + n_tasks * n_task)

    def forward(self, task_in: list[torch.Tensor], shared_in: torch.Tensor):
        sh = torch.stack([e(shared_in) for e in self.shared], 1)                      # B,S,D
        tk = [torch.stack([e(task_in[t]) for e in self.task[t]], 1) for t in range(self.n_tasks)]
        outs = []
        for t in range(self.n_tasks):
            experts = torch.cat([tk[t], sh], 1)                                       # B,(T+S),D
            g = F.softmax(self.gates[t](task_in[t]), -1).unsqueeze(-1)
            outs.append((g * experts).sum(1))
        new_shared = None
        if self.extract_shared:
            experts = torch.cat([sh] + tk, 1)
            g = F.softmax(self.shared_gate(shared_in), -1).unsqueeze(-1)
            new_shared = (g * experts).sum(1)
        return outs, new_shared


class UAMultiTaskNet(nn.Module):
    def __init__(self, cardinalities: list[int], n_cont: int = len(CONT_COLS), emb_dim: int = 16, cross_layers: int = 3,
                 deep_dims: list[int] | None = None, expert_dim: int = 128, n_shared: int = 2, n_task: int = 2,
                 id_dropout: float = 0.0, dropout: float = 0.0) -> None:
        super().__init__()
        deep_dims = deep_dims or [256, 128]
        self.embs = nn.ModuleList([nn.Embedding(c, emb_dim, padding_idx=0) for c in cardinalities])
        self.id_dropout = id_dropout
        self.high_idx = [CAT_COLS.index(c) for c in HIGH_CARD]
        d0 = emb_dim * len(cardinalities) + n_cont
        self.cross = nn.ModuleList([CrossLayerV2(d0) for _ in range(cross_layers)])
        self.deep = mlp(d0, deep_dims, p=dropout)
        d_bb = d0 + deep_dims[-1]
        self.proj = nn.Sequential(nn.Linear(d_bb, expert_dim), nn.ReLU())
        self.ple1 = PLELayer(expert_dim, expert_dim, len(TASKS), n_shared, n_task, extract_shared=True, p=dropout)
        self.ple2 = PLELayer(expert_dim, expert_dim, len(TASKS), n_shared, n_task, extract_shared=False, p=dropout)
        self.towers = nn.ModuleDict({t: mlp(expert_dim, [64], p=dropout) for t in TASKS})
        self.head_ctr, self.head_cti = nn.Linear(64, 1), nn.Linear(64, 1)
        self.head_ltv = nn.Linear(64, LTV_OUT)
        with torch.no_grad():                                      # sensible init: low pay-rate, mu ~ log $8, small IAA
            b = self.head_ltv.bias
            b.zero_()
            b[[0, 3]] = -2.5; b[[1, 4]] = 2.2; b[[2, 5]] = 0.0; b[[6, 7]] = -1.5
            self.head_ctr.bias.fill_(-2.3); self.head_cti.bias.fill_(-0.4)

    def forward(self, cat: torch.Tensor, cont: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.training and self.id_dropout > 0:                  # teaches the unknown-id embedding (cold-start creatives)
            cat = cat.clone()
            for j in self.high_idx:
                cat[:, j] = torch.where(torch.rand(cat.shape[0], device=cat.device) < self.id_dropout, torch.zeros_like(cat[:, j]), cat[:, j])
        x0 = torch.cat([e(cat[:, i]) for i, e in enumerate(self.embs)] + [cont], dim=1)
        xl = x0
        for layer in self.cross:
            xl = layer(x0, xl)
        h = self.proj(torch.cat([xl, self.deep(x0)], dim=1))
        outs, sh = self.ple1([h] * len(TASKS), h)
        outs, _ = self.ple2(outs, sh)
        tw = {t: self.towers[t](o) for t, o in zip(TASKS, outs)}
        return {"z_ctr": self.head_ctr(tw["ctr"]).squeeze(-1), "z_cti": self.head_cti(tw["cti"]).squeeze(-1), "ltv": self.head_ltv(tw["ltv"])}

    @staticmethod
    def decode(out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Raw heads -> calibrated-free probabilities and analytical expected LTVs (fp32)."""
        z_ctr, z_cti, o = out["z_ctr"].float(), out["z_cti"].float(), out["ltv"].float()
        pctr, pcti = torch.sigmoid(z_ctr), torch.sigmoid(z_cti)
        res = {"pctr": pctr, "pcti": pcti, "pipm": pctr * pcti}
        for k, (i0, ia) in {"7": (0, 6), "30": (3, 7)}.items():
            p_pay = torch.sigmoid(o[:, i0])
            mu, sigma = o[:, i0 + 1], F.softplus(o[:, i0 + 2]) + SIGMA_EPS
            iaa = F.softplus(o[:, ia])
            cond_mean = torch.exp((mu + 0.5 * sigma ** 2).clamp(max=10.0))
            res[f"p_pay{k}"], res[f"mu{k}"], res[f"sigma{k}"], res[f"iaa{k}"], res[f"cond_mean{k}"] = p_pay, mu, sigma, iaa, cond_mean
            res[f"pltv{k}"] = expected_ltv(p_pay, mu, sigma, iaa)
        # whale score: P(IAP spend >= $100 by D30) under the ZILLN mixture
        z = (math.log(100.0) - res["mu30"]) / res["sigma30"]       # python constant: CUDA-graph safe
        res["whale_score"] = res["p_pay30"] * 0.5 * torch.erfc(z / 1.4142135)
        return res
