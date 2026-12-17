"""Pytest suite: unit-economics math, GPU tensors, retrieval filters, shader invariants, serving parity, Flask endpoints.

Model-dependent tests need artifacts:  python scripts/run_pipeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features.feature_engineering import (FEATURE_COLS, ServingFeatureBuilder, build_matrix, expected_basket_margin, halo_profit,  # noqa: E402
                                              margin_tier, net_sku_margin)
from src.models.bid_shader import BidShader, expected_profit, max_profitable_cpm  # noqa: E402
from src.models.esmm_ple_ranker import ESMMPLE, predict_tensor  # noqa: E402
from src.utils.gpu_utils import get_device, load_config  # noqa: E402

CFG = load_config()
HAVE_ART = (ROOT / "output" / "models" / "esmm_ple.pt").exists() and (ROOT / "output" / "models" / "bid_shader.json").exists()
needs_art = pytest.mark.skipif(not HAVE_ART, reason="run scripts/run_pipeline.py first")


# ------------------------------------------------------------------ unit economics
def test_net_sku_margin_formula():
    assert net_sku_margin(100.0, 40.0, 10.0, 0.10) == pytest.approx(40.0)
    assert net_sku_margin(1000.0, 840.0, 25.0, 0.09) == pytest.approx(45.0)      # revenue trap: 4.5%


def test_expected_basket_margin_includes_halo_and_cap():
    assert halo_profit(1.0) == 0
    assert halo_profit(2.0) == pytest.approx(20.0)
    assert halo_profit(10.0) == 60.0                                               # capped
    assert expected_basket_margin(10.0, 10.0, 4.0, 0.05, 2.5) == pytest.approx(-4.5 + 30.0)   # loss leader becomes profitable


def test_margin_tiers():
    t = CFG["business"]["margin_tiers"]
    assert margin_tier(0.55, t) == "platinum" and margin_tier(0.04, t) == "bronze" and margin_tier(-0.1, t) == "loss_or_thin"


def test_cpm_and_expected_profit():
    ep = expected_profit(0.01, 50.0)
    assert ep == pytest.approx(0.5)
    assert max_profitable_cpm(ep, 4.0) == pytest.approx(125.0)


# ------------------------------------------------------------------ GPU tensors / ESMM
def test_esmm_identity_and_device():
    dev = get_device(CFG)
    m = ESMMPLE(10, 16, 2, 2, 8).to(dev)
    x = torch.randn(32, 10, device=dev)
    p = predict_tensor(m, x)
    assert p["pctcvr"].device.type == dev.type
    assert torch.allclose(p["pctcvr"], p["pctr"] * p["pcvr"], atol=1e-6)
    assert (p["pctcvr"] <= p["pctr"] + 1e-7).all()
    if torch.cuda.is_available():
        assert next(m.parameters()).is_cuda


def test_shader_invariants():
    sh = BidShader(100, 1000.0)
    sh.beta = np.array([2.0, 0, 0, 0.5, 0.7, 0.3, 0, 0, 0])
    sh.sigma = 0.6
    n = 50
    rng = np.random.default_rng(0)
    pc, price, floor = rng.uniform(0.002, 0.03, n), rng.uniform(20, 800, n), rng.uniform(2, 20, n)
    ep = pc * price * 0.3
    mx = ep * 1000 / 3.0
    b, w, s = sh.shade(mx, ep * 1000, floor, rng.integers(0, 3, n), pc, price, get_device(CFG))
    ok = mx > floor
    assert (b[ok] <= np.minimum(mx[ok], 1000.0) + 1e-3).all() and (b[ok] >= floor[ok] - 1e-3).all()
    assert (b[~ok] == 0).all()
    lo, hi = sh.win_prob(np.array([10.0]), np.array([0]), np.array([0.01]), np.array([100.0]), np.array([5.0])), \
        sh.win_prob(np.array([200.0]), np.array([0]), np.array([0.01]), np.array([100.0]), np.array([5.0]))
    assert hi[0] > lo[0]                                                           # win rate monotone in bid


# ------------------------------------------------------------------ artifacts-dependent
@pytest.fixture(scope="module")
def engine():
    from src.api.flask_app import InferenceEngine
    return InferenceEngine(CFG)


@pytest.fixture(scope="module")
def client(engine):
    from src.api.flask_app import create_app
    return create_app(engine).test_client()


@needs_art
def test_retrieval_respects_business_filters(engine):
    r = engine.retriever
    users = engine.users.iloc[:200]
    idx, sc = r.retrieve(users, k=50, apply_filters="full")
    idx = idx.cpu().numpy()
    finite = np.isfinite(sc.cpu().numpy())
    sk = engine.skus.iloc[idx[finite]]
    assert (sk.stock_qty >= CFG["business"]["min_stock"]).all()
    assert (sk.net_margin_pct >= CFG["business"]["min_net_margin_floor"]).all()


@needs_art
def test_serving_builder_matches_pandas_builder(engine):
    import pandas as pd
    sku_rows = np.array([3, 17, 250, 999])
    u = engine.users.iloc[[5]].copy()
    ctx = {"floor_cpm": 7.0, "recency_days": 2.0, "frequency_7d": 3.0, "cart_abandons_30d": 1.0, "hour": 20, "dow": 2, "device": 0, "exchange": 1}
    fast = ServingFeatureBuilder(engine.skus).build(sku_rows, {c: float(u.iloc[0][c]) for c in FEATURE_COLS[:9]}, ctx)
    ev = pd.DataFrame({"user_id": int(u.user_id.iloc[0]), "sku_id": sku_rows, **{k: v for k, v in ctx.items()}})
    slow = build_matrix(ev, u.set_index("user_id", drop=False), engine.skus_i).values
    assert np.allclose(fast, slow, atol=1e-5)


@needs_art
def test_health(client):
    j = client.get("/health").get_json()
    assert j["status"] == "ok" and "uptime_seconds" in j and "models" in j and "cuda_device" in j
    if torch.cuda.is_available():
        assert j["gpu"]["cuda_available"] is True


@needs_art
@pytest.mark.parametrize("strategy", ["profit_aware", "standard_roas"])
def test_bid_endpoint(client, strategy):
    r = client.post("/api/v1/bid", json={"user_profile": {"persona": "luxury_buyer"},
                                         "auction_context": {"floor_cpm": 8, "target_poas": 3}, "strategy": strategy, "top_k": 3})
    assert r.status_code == 200
    j = r.get_json()
    assert j["bid_decision"] in ("BID", "NO_BID") and len(j["carousel"]) == 3
    c = j["carousel"][0]
    for k in ("pCTR", "pCVR", "pReturn", "Net_Margin"):
        assert k in c
    assert abs(c["pCTCVR"] - c["pCTR"] * c["pCVR"]) < 1e-6
    assert j["inference_latency_ms"] > 0
    if j["bid_decision"] == "BID" and strategy == "profit_aware":
        assert j["floor_cpm"] <= j["Shaded_Bid_CPM"] <= j["max_profitable_cpm"] + 1e-6


@needs_art
def test_profit_aware_avoids_negative_margin_leads(client):
    j = client.post("/api/v1/bid", json={"user_profile": {"persona": "bargain_hunter"}, "auction_context": {"floor_cpm": 5},
                                         "strategy": "profit_aware", "top_k": 5}).get_json()
    assert all(c["expected_profit"] > 0 for c in j["carousel"][:1])


@needs_art
@pytest.mark.parametrize("body", [{"strategy": "bogus"}, {"user_profile": {"persona": "nope"}}, {"auction_context": {"floor_cpm": -1}},
                                  {"user_profile": {"user_id": 10 ** 9}}])
def test_bid_validation(client, body):
    assert client.post("/api/v1/bid", json=body).status_code in (400, 404)


@needs_art
def test_bid_rejects_non_json(client):
    assert client.post("/api/v1/bid", data="x", content_type="text/plain").status_code == 400


@needs_art
def test_feed_enrich_hides_cogs(client):
    body = {"platform": "meta", "skus": [
        {"sku_id": "T1", "price": 1000, "cogs": 840, "shipping_cost": 25, "return_rate": 0.09, "halo_multiplier": 1.1},
        {"sku_id": "G1", "price": 300, "cogs": 100, "shipping_cost": 8, "return_rate": 0.05, "halo_multiplier": 1.1},
        {"sku_id": "L1", "price": 15, "cogs": 15, "shipping_cost": 4, "return_rate": 0.05, "halo_multiplier": 3.0}]}
    r = client.post("/api/v1/feed/enrich", json=body)
    assert r.status_code == 200
    j = r.get_json()
    txt = r.get_data(as_text=True)
    assert '"cogs"' not in txt.lower() and "840" not in txt
    tiers = {s["sku_id"]: s["custom_label_0"] for s in j["skus"]}
    assert tiers["G1"] == "platinum" and tiers["T1"] == "bronze"
    mult = {s["sku_id"]: s["value_multiplier"] for s in j["skus"]}
    assert mult["G1"] > mult["T1"]
    assert client.post("/api/v1/feed/enrich", json={"skus": []}).status_code == 400
    assert client.post("/api/v1/feed/enrich", json={"skus": [{"sku_id": 1}]}).status_code == 400


@needs_art
def test_metrics_and_simulation(client):
    j = client.get("/api/v1/metrics").get_json()
    assert j["model_metrics"] and j["plots"]
    s = client.post("/api/v1/simulate/budget", json={"budget": 50000}).get_json()["results"]
    assert s["B_profit_aware"]["net_profit"] > s["A_standard_roas"]["net_profit"]
    assert abs(s["A_standard_roas"]["ad_spend"] - 50000) < 1000
    assert client.post("/api/v1/simulate/budget", json={"budget": 5}).status_code == 400


@needs_art
def test_latency_sla_p50(engine):
    engine.latencies.clear()
    for _ in range(30):
        engine.bid({"user_profile": {"persona": "general"}, "auction_context": {"floor_cpm": 6}})
    assert engine.latency_stats()["p50_ms"] < CFG["api"]["sla_ms"]


@needs_art
def test_bid_trace_has_stage_details(client):
    j = client.post("/api/v1/bid", json={"user_profile": {"persona": "bargain_hunter"}, "auction_context": {"floor_cpm": 8}, "trace": True}).get_json()
    t = j["trace"]
    assert t["retrieval"]["returned_after_filters"] > 0 and len(t["ranking"]["top_by_profit"]) == 5
    assert len(t["bidding"]["curve"]) == 40 and t["bidding"]["max_cpm"] >= 0
