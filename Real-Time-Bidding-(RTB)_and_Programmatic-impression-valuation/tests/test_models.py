"""Unit tests: DCNv2 shapes, ESMM identities, shader optimality & guardrails, censored NLL."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import features as F  # noqa: E402
from src.models.bid_shader import ClearingPriceNet, GPUSurplusOptimizer, censored_nll, norm_cdf  # noqa: E402
from src.models.dcnv2_esmm import DCNv2ESMM  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CARDS = [len(v) + 1 for v in F.CAT_VOCAB.values()]


def _batch(n=64):
    cat = torch.stack([torch.randint(0, c, (n,)) for c in CARDS], 1).to(DEV)
    return cat, torch.randn(n, len(F.CONT_FEATURES), device=DEV)


def test_dcnv2_esmm_shapes_and_identities():
    m = DCNv2ESMM(CARDS, len(F.CONT_FEATURES)).to(DEV).eval()
    cat, cont = _batch()
    o = m(cat, cont)
    for t in (o.pctr, o.pcvr, o.pctcvr, o.value):
        assert t.shape == (64,)
    assert torch.all((o.pctr > 0) & (o.pctr < 1)) and torch.all((o.pcvr > 0) & (o.pcvr < 1))
    assert torch.allclose(o.pctcvr, o.pctr * o.pcvr)
    assert torch.all(o.pctcvr <= o.pctr) and torch.all(o.value > 0)
    assert m.cross_interaction_matrix().shape == (m.in_dim, m.in_dim)


def test_cross_layer_is_low_rank_and_residual():
    m = DCNv2ESMM(CARDS, len(F.CONT_FEATURES), cross_rank=4).to(DEV)
    assert m.cross[0].U.weight.shape[0] == 4
    x = torch.randn(8, m.in_dim, device=DEV)
    zero = torch.zeros_like(x)
    assert torch.allclose(m.cross[0](x, zero), x * m.cross[0].V(m.cross[0].U(zero)))  # x0*(V U^T 0 + b) + 0


def test_expected_value_monotone_in_roas():
    m = DCNv2ESMM(CARDS, len(F.CONT_FEATURES)).to(DEV).eval()
    cat, cont = _batch(16)
    o = m(cat, cont)
    v4, v8 = 1000 * o.pctcvr * o.value / 4, 1000 * o.pctcvr * o.value / 8
    assert torch.all(v8 < v4)


@pytest.mark.parametrize("sigma", [0.15, 0.4, 0.8])
def test_shading_is_optimal_vs_bruteforce(sigma):
    opt = GPUSurplusOptimizer()
    v = torch.rand(500, device=DEV) * 40 + 2
    mu = torch.log(v * 0.6)
    sg = torch.full_like(v, sigma)
    r = opt.shade(v, mu, sg, reserve_floor=0.0, max_cap=1e6, alpha=1.0)
    b = torch.linspace(1e-3, 1, 20000, device=DEV)[None] * v[:, None]
    best = ((v[:, None] - b) * norm_cdf((torch.log(b) - mu[:, None]) / sg[:, None])).max(1).values
    assert torch.all(r.surplus >= best * 0.999)
    assert torch.all(r.bid <= v + 1e-5)


def test_guardrails_and_alpha():
    opt = GPUSurplusOptimizer()
    v = torch.tensor([5.0, 30.0, 80.0], device=DEV)
    mu, sg = torch.log(v * 0.7), torch.full_like(v, 0.3)
    r = opt.shade(v, mu, sg, reserve_floor=1.0, max_cap=20.0, alpha=1.0)
    assert torch.all(r.bid <= 20.0 + 1e-5) and torch.all(r.bid >= 1.0 - 1e-5)
    r0 = opt.shade(v, mu, sg, reserve_floor=0.5, max_cap=1e6, alpha=0.0)
    assert torch.allclose(r0.bid, v, atol=1e-4)  # alpha=0 -> truthful
    rh = opt.shade(v, mu, sg, reserve_floor=0.5, max_cap=1e6, alpha=0.5)
    r1 = opt.shade(v, mu, sg, reserve_floor=0.5, max_cap=1e6, alpha=1.0)
    assert torch.all(r1.bid <= rh.bid + 1e-5) and torch.all(rh.bid <= v + 1e-5)


def test_censored_nll_recovers_lognormal_parameters():
    g = torch.Generator().manual_seed(0)
    n = 20000
    z = torch.exp(2.0 + 0.4 * torch.randn(n, generator=g))
    bid = torch.exp(2.0 + 0.5 * torch.randn(n, generator=g))
    won = (bid >= z).float()
    m = torch.tensor(1.0, requires_grad=True); s = torch.tensor(0.0, requires_grad=True)
    opt = torch.optim.Adam([m, s], lr=0.05)
    for _ in range(400):
        opt.zero_grad()
        censored_nll(m.expand(n), s.exp().expand(n), won, z, bid).backward(); opt.step()
    assert abs(m.item() - 2.0) < 0.05 and abs(s.exp().item() - 0.4) < 0.05
    # naive (ignore censoring) estimate on won-only is biased low -> censoring-aware is the right thing
    naive = torch.log(z[won.bool()]).mean().item()
    assert naive < 2.0 - 0.05


def test_clearing_net_outputs_positive_sigma():
    net = ClearingPriceNet(CARDS, len(F.CONT_FEATURES)).to(DEV)
    cat, cont = _batch()
    mu, sg = net(cat, cont)
    assert mu.shape == sg.shape == (64,) and torch.all(sg > 0)
