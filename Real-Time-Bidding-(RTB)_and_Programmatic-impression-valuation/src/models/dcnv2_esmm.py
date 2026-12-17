"""DCNv2 (low-rank cross + deep) backbone with ESMM multi-task heads (pCTR, pCVR, booking value)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import torch
import torch.nn as nn


class FusedEmbedding(nn.Module):
    """One embedding table for all categorical features (single gather kernel; uniform dim)."""

    def __init__(self, cardinalities: list[int], dim: int):
        super().__init__()
        offs = torch.tensor([0] + list(torch.tensor(cardinalities).cumsum(0)[:-1].tolist()), dtype=torch.long)
        self.register_buffer("offsets", offs)
        self.emb = nn.Embedding(int(sum(cardinalities)), dim)
        self.dim, self.n = dim, len(cardinalities)

    def forward(self, cat: torch.Tensor) -> torch.Tensor:
        return self.emb(cat + self.offsets).flatten(1)

    @property
    def out_dim(self) -> int:
        return self.dim * self.n


class CrossLayerV2(nn.Module):
    """x_{l+1} = x0 * (V (U^T x_l) + b) + x_l   (low-rank DCN-v2)."""

    def __init__(self, dim: int, rank: int):
        super().__init__()
        self.U = nn.Linear(dim, rank, bias=False)
        self.V = nn.Linear(rank, dim, bias=True)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        return x0 * self.V(self.U(xl)) + xl


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


@dataclass
class ValuationOutput:
    ctr_logit: torch.Tensor
    cvr_logit: torch.Tensor
    log_value: torch.Tensor
    pctr: torch.Tensor
    pcvr: torch.Tensor
    pctcvr: torch.Tensor
    value: torch.Tensor


class DCNv2ESMM(nn.Module):
    def __init__(self, cardinalities: list[int], n_cont: int, embed_dim_max: int = 16, cross_layers: int = 3,
                 cross_rank: int = 16, deep_hidden: tuple[int, ...] = (256, 128), dropout: float = 0.1):
        super().__init__()
        self.embs = FusedEmbedding(cardinalities, min(embed_dim_max, 12))
        self.cont_proj = nn.Sequential(nn.LayerNorm(n_cont), nn.Linear(n_cont, 32), nn.SiLU())
        self.in_dim = self.embs.out_dim + 32
        self.cross = nn.ModuleList([CrossLayerV2(self.in_dim, cross_rank) for _ in range(cross_layers)])
        h0 = deep_hidden[0]
        layers: list[nn.Module] = [nn.Linear(self.in_dim, h0), nn.SiLU(), ResBlock(h0, dropout)]
        for a, b in zip(deep_hidden[:-1], deep_hidden[1:]):
            layers += [nn.Linear(a, b), nn.SiLU(), ResBlock(b, dropout)]
        self.deep = nn.Sequential(*layers)
        fused = self.in_dim + deep_hidden[-1]
        # ESMM: separate towers per task over the shared fused representation
        def tower() -> nn.Sequential:
            return nn.Sequential(nn.Linear(fused, 64), nn.SiLU(), nn.Linear(64, 1))
        self.ctr_tower, self.cvr_tower, self.val_tower = tower(), tower(), tower()
        self.log_value_bias = nn.Parameter(torch.tensor(6.0))

    def embed(self, cat: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.embs(cat), self.cont_proj(cont)], dim=-1)

    def forward(self, cat: torch.Tensor, cont: torch.Tensor) -> ValuationOutput:
        x0 = self.embed(cat, cont)
        xc = x0
        for layer in self.cross:
            xc = layer(x0, xc)
        h = torch.cat([xc, self.deep(x0)], dim=-1)
        ctr = self.ctr_tower(h).squeeze(-1)
        cvr = self.cvr_tower(h).squeeze(-1)
        lv = self.val_tower(h).squeeze(-1) + self.log_value_bias
        # float32 for the probability math regardless of autocast
        ctr, cvr, lv = ctr.float(), cvr.float(), lv.float()
        pctr, pcvr = torch.sigmoid(ctr), torch.sigmoid(cvr)
        return ValuationOutput(ctr, cvr, lv, pctr, pcvr, pctr * pcvr, torch.exp(lv.clamp(2.0, 11.0)))

    @torch.no_grad()
    def cross_interaction_matrix(self) -> torch.Tensor:
        """|V_l U_l^T| averaged over cross layers, shape [in_dim, in_dim]."""
        mats = [(l.V.weight @ l.U.weight).abs() for l in self.cross]
        return torch.stack(mats).mean(0)

    def feature_slices(self) -> list[int]:
        return [self.embs.dim] * self.embs.n + [32]


def expected_impression_value_cpm(out: ValuationOutput, target_roas: torch.Tensor | float, kappa: float) -> torch.Tensor:
    """v (CPM $) = 1000 * pCTR * pCVR * V_hat / tROAS * kappa (attribution/incrementality calibration)."""
    return 1000.0 * out.pctcvr * out.value * kappa / target_roas
