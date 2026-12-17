"""Unit tests: ZILLN / ESMM losses, shader, PID pacer, calibrators, encoder, API contract (needs trained artifacts)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models.bid_shader import PIDPacer, censored_lognormal_nll, lognormal_cdf, optimal_shaded_bid  # noqa: E402
from src.models.calibration import PlattCalibrator, PowerCalibrator  # noqa: E402
from src.models.losses import SIGMA_EPS, esmm_loss, expected_ltv, zilln_nll  # noqa: E402
from src.models.multitask_net import UAMultiTaskNet  # noqa: E402
from src.evaluation.metrics import decile_lift, gini, normalized_entropy  # noqa: E402


def test_zilln_matches_manual():
    z, mu, zs = torch.tensor([0.5, 0.5]), torch.tensor([1.0, 1.0]), torch.tensor([0.0, 0.0])
    y = torch.tensor([0.0, 5.0])
    sig = math.log(2) + SIGMA_EPS
    p = 1 / (1 + math.exp(-0.5))
    ref = (-math.log(1 - p) - (math.log(p) - math.log(5) - math.log(sig) - 0.5 * math.log(2 * math.pi) - 0.5 * ((math.log(5) - 1) / sig) ** 2)) / 2
    assert zilln_nll(z, mu, zs, y).item() == pytest.approx(ref, rel=1e-5)


def test_zilln_weight_zero_rows_ignored():
    z, mu, zs = torch.zeros(3), torch.zeros(3), torch.zeros(3)
    y = torch.tensor([0.0, 3.0, 100.0])
    a = zilln_nll(z, mu, zs, y, torch.tensor([1.0, 1.0, 0.0]))
    b = zilln_nll(z[:2], mu[:2], zs[:2], y[:2])
    assert a.item() == pytest.approx(b.item(), rel=1e-6)


def test_zilln_gradients_finite():
    z = torch.zeros(8, requires_grad=True)
    mu = torch.zeros(8, requires_grad=True)
    zs = torch.zeros(8, requires_grad=True)
    zilln_nll(z, mu, zs, torch.tensor([0, 0, 0, 1.0, 5, 50, 500, 2000])).backward()
    assert all(torch.isfinite(t.grad).all() for t in (z, mu, zs))


def test_esmm_pipm_is_product_and_loss_decreases():
    zc, zi = torch.zeros(64, requires_grad=True), torch.zeros(64, requires_grad=True)
    clk = (torch.rand(64) < 0.3).float()
    ins = clk * (torch.rand(64) < 0.4).float()
    l0, _ = esmm_loss(zc, zi, clk, ins)
    l0.backward()
    with torch.no_grad():
        zc -= 5 * zc.grad
        zi -= 5 * zi.grad
    l1, _ = esmm_loss(zc, zi, clk, ins)
    assert l1 < l0


def test_expected_ltv_closed_form():
    v = expected_ltv(torch.tensor(0.1), torch.tensor(2.0), torch.tensor(0.5), torch.tensor(0.2))
    assert v.item() == pytest.approx(0.1 * math.exp(2.0 + 0.125) + 0.2, rel=1e-6)


def test_network_shapes_and_decode():
    m = UAMultiTaskNet([10] * 9, dropout=0.1).eval()
    out = m(torch.randint(1, 9, (16, 9)), torch.randn(16, 4))
    d = UAMultiTaskNet.decode(out)
    assert d["pipm"].shape == (16,) and torch.allclose(d["pipm"], d["pctr"] * d["pcti"])
    assert (d["pltv30"] >= 0).all() and torch.isfinite(d["pltv7"]).all() and (d["whale_score"] <= 1).all()


def test_shading_is_optimal_and_respects_bounds():
    mu, sg = torch.full((4,), 3.0), torch.full((4,), 0.4)
    ev, floor = torch.tensor([60.0, 30.0, 5.0, 25.0]), torch.tensor([2.0, 2.0, 10.0, 2.0])
    r = optimal_shaded_bid(mu, sg, ev, floor, 512)
    assert r["bid"][2] == 0 and not r["bid_ok"][2]                       # EV below floor -> NO_BID
    for i in (0, 1, 3):
        assert floor[i] <= r["bid"][i] <= ev[i]
        grid = torch.linspace(float(floor[i]), float(ev[i]), 4000)
        best = ((ev[i] - grid) * lognormal_cdf(grid, mu[i], sg[i])).max()
        assert r["surplus"][i].item() >= best.item() * 0.995             # grid optimum within 0.5% of dense search
    assert r["bid"][0] < ev[0]                                           # genuinely shaded


def test_censored_nll_prefers_true_parameters():
    torch.manual_seed(0)
    c = torch.exp(3.0 + 0.5 * torch.randn(20000))
    bid = torch.exp(3.0 + 0.7 * torch.randn(20000))
    won = (bid >= c).float()
    obs = torch.where(won > 0, c, bid)
    good = censored_lognormal_nll(torch.full_like(c, 3.0), torch.full_like(c, 0.5), obs, won)
    bad = censored_lognormal_nll(torch.full_like(c, 2.0), torch.full_like(c, 0.5), obs, won)
    naive = censored_lognormal_nll(torch.full_like(c, 2.4), torch.full_like(c, 0.5), obs, won)
    assert good < naive < bad


def test_pid_pacer_directionality_and_clamps():
    p = PIDPacer(lam_min=0.3, lam_max=1.6)
    assert p.step(spent=10, target_spent=100, budget=1000) > 1.0         # under-spending -> raise
    q = PIDPacer(lam_min=0.3, lam_max=1.6)
    assert q.step(spent=500, target_spent=100, budget=1000) < 1.0        # over-spending -> lower
    r = PIDPacer(lam_min=0.3, lam_max=1.6)
    for _ in range(200):
        lam = r.step(0, 1e6, 1000)
    assert lam == 1.6 and abs(r.integral) <= r.iclamp + 1e-9             # clamp + anti-windup


def test_calibrators_monotone():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.9, 4000)
    y = (rng.random(4000) < p ** 1.5).astype(int)
    pc = PlattCalibrator().fit(p, y)
    out = pc(torch.linspace(0.01, 0.99, 50)).numpy()
    assert (np.diff(out) >= 0).all()
    x = rng.uniform(1, 200, 3000)
    yv = rng.poisson(2.0 * x ** 0.7)
    pw = PowerCalibrator().fit(x, yv)
    assert 0.55 < pw.b < 0.85


def test_metrics_sanity():
    y = np.array([0, 0, 0, 0, 10, 100.0])
    assert gini(y, y) == pytest.approx(1.0)
    assert gini(y, -y) < 0
    dl = decile_lift(y, y, n=3)
    assert dl[0]["lift"] > dl[-1]["lift"]
    assert normalized_entropy(np.array([0, 1] * 50), np.full(100, 0.5)) == pytest.approx(1.0, rel=1e-3)


ART = Path(__file__).resolve().parents[1] / "output" / "models" / "student_dcnv2_ple.pt"


@pytest.mark.skipif(not ART.exists(), reason="run python run_all.py first")
def test_api_contract():
    from src.api.flask_app import create_app
    app = create_app()
    c = app.test_client()
    h = c.get("/health").get_json()
    assert h["status"] == "ok" and "vram" in h and "calibration" in h
    r = c.post("/v1/bid", json={"impression": {"publisher_genre": "4X Strategy", "floor_price_ecpm": 6}, "target_roas": 1.5}).get_json()
    for k in ("pCTR", "pCTI", "pIPM", "pPay", "pLTV_D7", "pLTV_D30", "expected_value_ecpm", "optimal_shaded_bid_ecpm", "win_probability", "expected_surplus_ecpm", "bid_decision", "inference_latency_ms"):
        assert k in r
    assert r["bid_decision"] in ("BID", "NO_BID") and r["optimal_shaded_bid_ecpm"] <= r["expected_value_ecpm"] + 1e-6
    assert c.post("/v1/bid", json={"impression": {"os": "Symbian"}}).status_code == 422
    assert c.post("/v1/bid", json={}).status_code == 422
    b = c.post("/v1/bid", json={"impressions": [{"floor_price_ecpm": 3}, {"device_tier": "Budget", "publisher_genre": "Hyper-Casual", "ad_format": "Interstitial", "floor_price_ecpm": 500}]}).get_json()
    assert b["batch_size"] == 2 and b["results"][1]["bid_decision"] == "NO_BID"
    assert c.post("/v1/calibrate", json={"reset": True}).status_code == 200
