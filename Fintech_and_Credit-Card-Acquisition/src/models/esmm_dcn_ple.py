"""GPU multi-task funnel model: shared embeddings -> DCNv2 (cross || deep) -> PLE experts -> 4 heads, ESMM joint loss."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.features import CARDINALITIES, CONT_COLS

TASKS = ("ctr", "cvr", "approval", "bounty")


class CrossNetV2(nn.Module):
    """DCNv2 full-rank cross layers: x_{l+1} = x0 * (W_l x_l + b_l) + x_l  (explicit bounded-degree interactions)."""

    def __init__(self, dim: int, layers: int) -> None:
        super().__init__()
        self.lins = nn.ModuleList([nn.Linear(dim, dim) for _ in range(layers)])

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for lin in self.lins:
            x = x0 * lin(x) + x
        return x


def mlp(d_in: int, d_out: int, hidden: int | None = None, dropout: float = 0.0) -> nn.Sequential:
    h = hidden or d_out
    return nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(h, d_out), nn.ReLU())


class PLELayer(nn.Module):
    """Progressive Layered Extraction level: task-specific + shared experts, per-task softmax gates."""

    def __init__(self, d_in: int, h: int, n_tasks: int, n_shared: int, n_task: int, last: bool, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_tasks, self.n_task, self.last = n_tasks, n_task, last
        self.task_experts = nn.ModuleList([nn.ModuleList([mlp(d_in, h, dropout=dropout) for _ in range(n_task)]) for _ in range(n_tasks)])
        self.shared_experts = nn.ModuleList([mlp(d_in, h, dropout=dropout) for _ in range(n_shared)])
        self.task_gates = nn.ModuleList([nn.Linear(d_in, n_task + n_shared) for _ in range(n_tasks)])
        self.shared_gate = None if last else nn.Linear(d_in, n_tasks * n_task + n_shared)

    def forward(self, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        shared_in = inputs[-1]
        shared_out = [e(shared_in) for e in self.shared_experts]
        outs, all_task = [], []
        for k in range(self.n_tasks):
            t_out = [e(inputs[k]) for e in self.task_experts[k]]
            all_task += t_out
            stack = torch.stack(t_out + shared_out, dim=1)
            g = F.softmax(self.task_gates[k](inputs[k]), dim=-1).unsqueeze(-1)
            outs.append((g * stack).sum(1))
        if not self.last:
            stack = torch.stack(all_task + shared_out, dim=1)
            g = F.softmax(self.shared_gate(shared_in), dim=-1).unsqueeze(-1)
            outs.append((g * stack).sum(1))
        return outs


class ESMMDCNPLE(nn.Module):
    """Outputs logits for pCTR, pCVR|click, pApproval|application and a positive $ expected-bounty regression."""

    def __init__(self, emb_dim: int = 8, cross_layers: int = 3, deep_dim: int = 64, expert_dim: int = 64,
                 n_shared_experts: int = 2, n_task_experts: int = 2, ple_levels: int = 2, tower_dim: int = 32,
                 bounty_scale: float = 100.0, dropout: float = 0.1, n_cont: int = len(CONT_COLS)) -> None:
        super().__init__()
        self.bounty_scale = bounty_scale
        self.embs = nn.ModuleList([nn.Embedding(c, emb_dim, padding_idx=0) for c in CARDINALITIES])
        d0 = emb_dim * len(CARDINALITIES) + n_cont
        self.cross = CrossNetV2(d0, cross_layers)
        self.deep = mlp(d0, deep_dim, deep_dim)
        d_in = d0 + deep_dim
        n_tasks = len(TASKS)
        self.ple = nn.ModuleList([PLELayer(d_in if i == 0 else expert_dim, expert_dim, n_tasks, n_shared_experts,
                                           n_task_experts, last=(i == ple_levels - 1), dropout=dropout) for i in range(ple_levels)])
        self.towers = nn.ModuleList([nn.Sequential(nn.Linear(expert_dim, tower_dim), nn.ReLU(), nn.Linear(tower_dim, 1))
                                     for _ in range(n_tasks)])

    def forward(self, cat: torch.Tensor, cont: torch.Tensor) -> dict[str, torch.Tensor]:
        x0 = torch.cat([e(cat[:, i]) for i, e in enumerate(self.embs)] + [cont], dim=1)
        z = torch.cat([self.cross(x0), self.deep(x0)], dim=1)
        feats = [z] * (len(TASKS) + 1)
        for layer in self.ple:
            feats = layer(feats)
        o = [t(f).squeeze(-1).float() for t, f in zip(self.towers, feats)]
        return {"ctr": o[0], "cvr": o[1], "approval": o[2], "bounty": F.softplus(o[3]) * self.bounty_scale}

    @torch.inference_mode()
    def predict(self, cat: torch.Tensor, cont: torch.Tensor) -> dict[str, torch.Tensor]:
        o = self.forward(cat, cont)
        return {"p_ctr": torch.sigmoid(o["ctr"]), "p_cvr": torch.sigmoid(o["cvr"]),
                "p_approval": torch.sigmoid(o["approval"]), "bounty": o["bounty"]}


def _bce_prob(p: torch.Tensor, y: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    p = p.clamp(eps, 1 - eps)
    return -(y * torch.log(p) + (1 - y) * torch.log1p(-p))


def esmm_loss(out: dict[str, torch.Tensor], b: dict[str, torch.Tensor], aux_w: float, bounty_w: float,
              huber_delta: float, bounty_scale: float) -> tuple[torch.Tensor, dict[str, float]]:
    """L = BCE(click, pCTR) + BCE(app, pCTR*pCVR) + w_delay * BCE(approve, pCTR*pCVR*pAppr)   (entire space)
         + aux * [BCE(app|click) + w_delay*BCE(approve|app)]  (conditional stabilisers for sparse labels)
         + bounty_w * Huber(bounty | approved).
    `b['approve_mask']` is 0 for decisions still pending (never treated as rejections); `b['w']` is the IPW weight."""
    p_ctr, p_cvr, p_apr = torch.sigmoid(out["ctr"]), torch.sigmoid(out["cvr"]), torch.sigmoid(out["approval"])
    p_ctcvr = p_ctr * p_cvr
    l_ctr = F.binary_cross_entropy_with_logits(out["ctr"], b["click"])
    l_ctcvr = _bce_prob(p_ctcvr, b["app"]).mean()
    m, w = b["approve_mask"], b["w"]
    l_appr = (w * m * _bce_prob(p_ctcvr * p_apr, b["approve"])).sum() / m.sum().clamp_min(1.0)
    ck = b["click"]
    l_cvr_c = (ck * F.binary_cross_entropy_with_logits(out["cvr"], b["app"], reduction="none")).sum() / ck.sum().clamp_min(1.0)
    am = b["app"] * m
    l_apr_c = (am * w * F.binary_cross_entropy_with_logits(out["approval"], b["approve"], reduction="none")).sum() / am.sum().clamp_min(1.0)
    bm = b["bounty_mask"]
    hub = F.huber_loss(out["bounty"] / bounty_scale, b["bounty"] / bounty_scale, delta=huber_delta, reduction="none")
    l_b = (bm * hub).sum() / bm.sum().clamp_min(1.0)
    total = l_ctr + l_ctcvr + l_appr + aux_w * (l_cvr_c + l_apr_c) + bounty_w * l_b
    parts = {"ctr": l_ctr.item(), "ctcvr": l_ctcvr.item(), "ctcvr_approval": l_appr.item(), "aux": (l_cvr_c + l_apr_c).item(), "bounty": l_b.item()}
    return total, parts
