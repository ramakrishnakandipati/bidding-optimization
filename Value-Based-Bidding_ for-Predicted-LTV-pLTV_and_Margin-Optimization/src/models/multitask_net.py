"""PyTorch multi-task hurdle network: P(cancel), P(repeat | not cancelled), E[repeat margin | repeat]."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def tweedie_deviance(y: torch.Tensor, mu: torch.Tensor, p: float = 1.5, eps: float = 1e-6) -> torch.Tensor:
    """Per-sample unit Tweedie deviance (1<p<2); >= 0 and == 0 iff y == mu.

    d = 2 * [ y^(2-p)/((1-p)(2-p)) - y*mu^(1-p)/(1-p) + mu^(2-p)/(2-p) ]
    """
    y = y.clamp_min(0.0)
    mu = mu.clamp_min(eps)
    a = y.pow(2 - p) / ((1 - p) * (2 - p))
    b = y * mu.pow(1 - p) / (1 - p)
    c = mu.pow(2 - p) / (2 - p)
    return 2.0 * (a - b + c)


class _ResBlock(nn.Module):
    def __init__(self, d: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.fc2(self.drop(F.silu(self.fc1(self.norm(x)))))
        return x + self.drop(h)


class MultiTaskHurdleNet(nn.Module):
    def __init__(self, cat_cardinality: list[int], n_num: int, emb_dim: int = 8, hidden: int = 192,
                 n_blocks: int = 3, dropout: float = 0.1, tweedie_p: float = 1.5):
        super().__init__()
        self.tweedie_p = tweedie_p
        self.embs = nn.ModuleList([nn.Embedding(c, emb_dim) for c in cat_cardinality])
        d_in = emb_dim * len(cat_cardinality) + n_num
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.Sequential(*[_ResBlock(hidden, dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden)
        self.head_cancel = nn.Linear(hidden, 1)
        self.head_repeat = nn.Linear(hidden, 1)
        self.head_margin = nn.Linear(hidden, 1)
        self.log_var = nn.Parameter(torch.zeros(3))   # Kendall uncertainty weighting (per task)

    def forward(self, cat: torch.Tensor, num: torch.Tensor):
        e = torch.cat([emb(cat[:, i]) for i, emb in enumerate(self.embs)], dim=1)
        h = self.out_norm(self.blocks(self.inp(torch.cat([e, num], dim=1))))
        return (self.head_cancel(h).squeeze(-1), self.head_repeat(h).squeeze(-1),
                F.softplus(self.head_margin(h).squeeze(-1)) + 1e-4)

    def loss(self, out, y_cancel, y_repeat, y_margin, w_repeat=None):
        """Joint loss. Repeat & margin heads are masked: repeat only on non-cancelled rows,
        margin only on non-cancelled *repeaters*."""
        logit_c, logit_r, mu = out
        y_cancel, y_repeat, y_margin = y_cancel.float(), y_repeat.float(), y_margin.float()
        m_rep = (y_cancel == 0).float()
        m_mar = m_rep * (y_repeat == 1).float()
        w = torch.ones_like(y_cancel) if w_repeat is None else w_repeat
        l_c = F.binary_cross_entropy_with_logits(logit_c.float(), y_cancel)
        l_r = (F.binary_cross_entropy_with_logits(logit_r.float(), y_repeat, reduction="none") * m_rep * w).sum() \
            / (m_rep * w).sum().clamp_min(1.0)
        l_m = (tweedie_deviance(y_margin, mu.float(), self.tweedie_p) * m_mar).sum() / m_mar.sum().clamp_min(1.0)
        ls = self.log_var
        total = torch.exp(-ls[0]) * l_c + ls[0] + torch.exp(-ls[1]) * l_r + ls[1] + torch.exp(-ls[2]) * l_m + ls[2]
        return total, {"cancel": l_c.detach(), "repeat": l_r.detach(), "margin": l_m.detach()}
