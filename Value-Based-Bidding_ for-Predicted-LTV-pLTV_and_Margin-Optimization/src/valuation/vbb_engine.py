"""VBB valuation + signal shaping.

V_raw = (G*M - C_var)*(1-Pc) + (1-Pc)*Pr*E[Mrep]*gamma
V_bid = min(V_max, max(V_min, V_raw)) [+ optional 7-tier bucketing]
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class VBBParams:
    gamma: float = 0.90
    v_min: float = 0.50
    v_max: float = 2500.0
    cap_mode: str = "fixed"          # fixed | percentile
    cap_percentile: float = 99.0
    n_buckets: int = 7
    bucketing: bool = False

    @classmethod
    def from_config(cls, cfg: dict) -> "VBBParams":
        v = cfg["vbb"]
        return cls(v["gamma_discount"], v["min_bid_value"], v["max_bid_value"], v["cap_mode"],
                   v["cap_percentile"], v["n_buckets"], v["bucketing"])


def raw_value(g, m, c_var, p_cancel, p_repeat, e_margin, gamma=0.9) -> dict:
    """Vectorised V_raw decomposition (works on scalars or arrays)."""
    g, m, c_var = np.asarray(g, float), np.asarray(m, float), np.asarray(c_var, float)
    p_cancel, p_repeat, e_margin = (np.asarray(x, float) for x in (p_cancel, p_repeat, e_margin))
    gross_margin = g * m
    immediate_pre = gross_margin - c_var
    immediate = immediate_pre * (1 - p_cancel)
    pltv = (1 - p_cancel) * p_repeat * e_margin * gamma
    return {"gross_margin": gross_margin, "immediate_pre_haircut": immediate_pre,
            "cancel_haircut": immediate_pre - immediate, "immediate_net_margin": immediate,
            "predicted_pltv_net": pltv, "v_raw": immediate + pltv}


def bucket_edges(v_min: float, v_max: float, n: int = 7) -> np.ndarray:
    """n+1 log-spaced edges between v_min and v_max."""
    return np.geomspace(max(v_min, 1e-3), v_max, n + 1)


def apply_bucketing(v, v_min, v_max, n=7):
    """Map V into n discrete tiers (geometric midpoint of the tier). Returns (value, tier_index 1..n)."""
    edges = bucket_edges(v_min, v_max, n)
    tier = np.clip(np.digitize(v, edges[1:-1]), 0, n - 1)
    mids = np.sqrt(edges[:-1] * edges[1:])
    return np.round(mids[tier], 2), tier + 1


class VBBEngine:
    """Applies guardrails; `fit_cap` learns the p99 cap from reference values when cap_mode=percentile."""

    def __init__(self, params: VBBParams):
        self.params = params
        self.fitted_cap: float | None = None

    def fit_cap(self, v_raw_ref) -> "VBBEngine":
        self.fitted_cap = float(np.percentile(v_raw_ref, self.params.cap_percentile))
        return self

    @property
    def v_max(self) -> float:
        if self.params.cap_mode == "percentile" and self.fitted_cap is not None:
            return max(self.fitted_cap, self.params.v_min)
        return self.params.v_max

    def shape(self, v_raw, bucketing: bool | None = None) -> dict:
        p = self.params
        v_raw = np.asarray(v_raw, float)
        floored = v_raw < p.v_min
        capped = v_raw > self.v_max
        v = np.minimum(self.v_max, np.maximum(p.v_min, v_raw))
        out = {"v_bid": np.round(v, 2), "floored": floored, "capped": capped, "clamped": floored | capped}
        if p.bucketing if bucketing is None else bucketing:
            out["v_bid"], out["bucket"] = apply_bucketing(v, p.v_min, self.v_max, p.n_buckets)
        return out

    def value(self, g, m, c_var, p_cancel, p_repeat, e_margin, bucketing: bool | None = None) -> dict:
        r = raw_value(g, m, c_var, p_cancel, p_repeat, e_margin, self.params.gamma)
        r.update(self.shape(r["v_raw"], bucketing))
        return r


def translate_troas(gross_troas: float, v_bid_sum: float, gross_sum: float) -> dict:
    """tROAS_net = tROAS_gross * sum(V_bid) / sum(G)."""
    ratio = float(v_bid_sum) / float(gross_sum) if gross_sum else 0.0
    return {"gross_troas": gross_troas, "value_to_gross_ratio": ratio, "net_troas": gross_troas * ratio}
