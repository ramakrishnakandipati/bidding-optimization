"""Unit + integration tests: math invariants, masking, Tweedie, OCI schema, API."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.generator import generate
from src.models.multitask_net import MultiTaskHurdleNet, tweedie_deviance
from src.utils.device import load_config
from src.valuation.oci_formatter import OCIFormatter, hash_email, sha256_hex
from src.valuation.vbb_engine import VBBEngine, VBBParams, apply_bucketing, raw_value, translate_troas

CFG = load_config()
HAVE_MODELS = (ROOT / "output" / "models" / "manifest.json").exists()


# ---------------- generator
def test_generator_domain_logic():
    df = generate(5000, seed=1)
    assert not ((df.is_cancelled == 1) & (df.has_repeat_90d == 1)).any()          # repeat only if not cancelled
    assert (df.realized_repeat_margin_90d[df.has_repeat_90d == 0] == 0).all()     # zero-inflation
    assert df.tier_margin_rate.between(0.12, 0.72).all()
    exp = (1 - df.is_cancelled) * (df.gross_value * df.tier_margin_rate - df.variable_fulfillment_cost) + df.realized_repeat_margin_90d
    assert np.allclose(exp, df.realized_total_net_margin, atol=0.02)
    hi = df[df.lead_time_days > 120].is_cancelled.mean(); lo = df[df.lead_time_days < 10].is_cancelled.mean()
    assert hi > lo


# ---------------- VBB math
def test_raw_value_hand_example():
    r = raw_value(500, 0.4, 60, 0.3, 0.2, 300, gamma=0.9)
    assert r["v_raw"] == pytest.approx((200 - 60) * 0.7 + 0.7 * 0.2 * 300 * 0.9)


def test_certain_cancel_zero_raw():
    assert raw_value(500, 0.4, 60, 1.0, 0.9, 300)["v_raw"] == 0.0


def test_floor_cap_invariants_and_flag():
    eng = VBBEngine(VBBParams(v_min=0.5, v_max=2500))
    v_raw = np.array([-300.0, 0.0, 0.49, 10.0, 2500.0, 9000.0])
    s = eng.shape(v_raw)
    assert (s["v_bid"] >= 0.5).all() and (s["v_bid"] <= 2500).all()
    assert s["floored"].tolist() == [True, True, True, False, False, False]
    assert s["capped"].tolist() == [False] * 5 + [True]
    assert s["clamped"].tolist() == [True, True, True, False, False, True]


def test_percentile_cap():
    eng = VBBEngine(VBBParams(cap_mode="percentile", cap_percentile=99))
    x = np.random.default_rng(0).lognormal(5, 1, 10000)
    eng.fit_cap(x)
    assert eng.shape(x)["v_bid"].max() <= np.percentile(x, 99) + 0.01


def test_bucketing_max_seven_tiers():
    x = np.random.default_rng(1).lognormal(5, 2, 20000)
    v, tier = apply_bucketing(np.clip(x, 0.5, 2500), 0.5, 2500, 7)
    assert set(tier) <= set(range(1, 8)) and len(np.unique(v)) <= 7


def test_troas_translator():
    t = translate_troas(4.0, 300.0, 1000.0)
    assert t["net_troas"] == pytest.approx(1.2)


# ---------------- network
def test_tweedie_non_negative_and_zero_at_match():
    y = torch.tensor([0.0, 1.0, 5.0, 100.0]); mu = torch.tensor([0.5, 1.0, 2.0, 100.0])
    d = tweedie_deviance(y, mu)
    assert (d >= 0).all() and d[1] == pytest.approx(0, abs=1e-5) and d[3] == pytest.approx(0, abs=1e-4)


def _net():
    return MultiTaskHurdleNet([4, 3], 5, emb_dim=4, hidden=16, n_blocks=1)


def test_net_shapes():
    out = _net()(torch.randint(0, 3, (8, 2)), torch.randn(8, 5))
    assert all(o.shape == (8,) for o in out) and (out[2] > 0).all()


def test_cancellation_masking():
    """Repeat/margin loss must ignore cancelled rows entirely."""
    torch.manual_seed(0)
    net = _net()
    cat, num = torch.randint(0, 3, (6, 2)), torch.randn(6, 5)
    out = net(cat, num)
    yc = torch.tensor([0, 0, 0, 1, 1, 1.]); yr = torch.tensor([1, 0, 1, 0, 0, 0.]); ym = torch.tensor([50, 0, 20, 0, 0, 0.])
    base, p1 = net.loss(out, yc, yr, ym)
    yr2, ym2 = yr.clone(), ym.clone()
    yr2[3:] = 1.0; ym2[3:] = 999.0                       # corrupt labels on cancelled rows
    _, p2 = net.loss(out, yc, yr2, ym2)
    assert float(p1["repeat"]) == pytest.approx(float(p2["repeat"])) and float(p1["margin"]) == pytest.approx(float(p2["margin"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_forward():
    net = _net().cuda()
    out = net(torch.randint(0, 3, (16, 2), device="cuda"), torch.randn(16, 5, device="cuda"))
    assert out[0].is_cuda and out[0].shape == (16,)


# ---------------- OCI
def test_oci_google_schema_and_hashing():
    o = OCIFormatter(CFG)
    c = o.google_click_conversion(gclid="g1", order_id="O1", conversion_time="2025-03-01 10:00:00", value=123.456, email=" Foo@Gmail.com ")
    for k in ("gclid", "conversionAction", "conversionDateTime", "conversionValue", "currencyCode", "orderId", "userIdentifiers"):
        assert k in c
    assert c["conversionValue"] == 123.46 and c["conversionDateTime"] == "2025-03-01 10:00:00+00:00"
    assert c["userIdentifiers"][0]["hashedEmail"] == sha256_hex("foo@gmail.com")
    assert hash_email("A.B+x@gmail.com") == sha256_hex("ab@gmail.com")


def test_oci_adjustments():
    o = OCIFormatter(CFG)
    r = o.google_adjustment(order_id="O1", adjustment_type="retraction", adjustment_time="2025-03-05")
    assert r["adjustmentType"] == "RETRACTION" and "restatementValue" not in r
    s = o.google_adjustment(order_id="O1", adjustment_type="RESTATEMENT", adjustment_time="2025-03-05", restatement_value=410)
    assert s["restatementValue"]["adjustedValue"] == 410.0
    with pytest.raises(ValueError):
        o.google_adjustment(order_id="O1", adjustment_type="RESTATEMENT", adjustment_time="2025-03-05")
    with pytest.raises(ValueError):
        o.google_adjustment(order_id="O1", adjustment_type="BOGUS", adjustment_time="2025-03-05")


def test_meta_event():
    e = OCIFormatter(CFG).meta_event(event_id="O1", event_time="2025-03-01 10:00:00", value=50, predicted_ltv=12, email="a@b.com", fbclid="abc")
    assert e["event_name"] == "Purchase" and e["custom_data"]["value"] == 50 and e["custom_data"]["predicted_ltv"] == 12
    assert e["user_data"]["fbc"].startswith("fb.1.") and isinstance(e["event_time"], int)


# ---------------- API (needs trained artifacts)
@pytest.fixture(scope="module")
def client():
    if not HAVE_MODELS:
        pytest.skip("run scripts/run_pipeline.py first")
    from src.api.app import create_app
    return create_app(CFG).test_client()


EV = {"gross_value": 640, "tier_margin_rate": 0.42, "variable_fulfillment_cost": 70, "lead_time_days": 45, "is_refundable": 1,
      "gclid": "abc", "email": "g@example.com"}


def test_api_health(client):
    j = client.get("/api/v1/health").get_json()
    assert j["status"] == "ok" and j["device"] and set(j["models_loaded"]) == {"pytorch", "xgboost"}


def test_api_single(client):
    r = client.post("/api/v1/score/single", json=EV)
    j = r.get_json()
    assert r.status_code == 200 and CFG["vbb"]["min_bid_value"] <= j["vbb_upload_value"] <= CFG["vbb"]["max_bid_value"]
    assert 0 <= j["p_cancel"] <= 1 and "google_ads_oci" in j and "latency_ms" in j and "clamped_flag" in j


def test_api_validation(client):
    assert client.post("/api/v1/score/single", json={"gross_value": -5}).status_code == 422
    assert client.post("/api/v1/score/batch", json={"events": []}).status_code == 422
    assert client.post("/api/v1/oci/adjustment", json={"order_id": "x"}).status_code == 422


def test_api_batch_and_limit(client):
    r = client.post("/api/v1/score/batch", json={"events": [EV] * 50, "include_events": False})
    j = r.get_json()
    assert r.status_code == 200 and j["summary"]["n"] == 50 and "events" not in j
    big = client.post("/api/v1/score/batch", json={"events": [EV] * (CFG["api"]["max_batch"] + 1)})
    assert big.status_code == 413


def test_api_adjustment(client):
    r = client.post("/api/v1/oci/adjustment", json={"order_id": "O9", "adjustment_type": "RETRACTION"})
    assert r.status_code == 200 and r.get_json()["payload"]["conversionAdjustments"][0]["adjustmentType"] == "RETRACTION"


def test_api_troas(client):
    j = client.post("/api/v1/simulate/troas", json={"gross_troas": 4.0}).get_json()
    assert 0 < j["net_troas"] < 4.0 and "projected" in j


# ---------------- end-to-end flows
@pytest.mark.skipif(not HAVE_MODELS, reason="run scripts/run_pipeline.py first")
def test_end_to_end_flows():
    import json
    from src.evaluation.flows import build_flows
    from src.valuation.scoring_service import ScoringService
    svc = ScoringService(CFG)
    ho = pd.read_parquet(ROOT / "output" / "data" / "holdout_scored.parquet")
    rep = json.loads((ROOT / "output" / "metrics" / "evaluation_report.json").read_text())
    fl = build_flows(svc, ho, rep)
    assert [f["id"] for f in fl["flows"]] == ["A", "B", "C", "D"]
    for f in fl["flows"]:
        assert len(f["examples"]) == 2
        for e in f["examples"]:
            assert len(e["stages"]) == 6 and "V_bid $" in e["overall"]
            assert e["stages"][4]["metrics"]["schema checks passed"] == "6/6"
    d = {e["label"][:2]: e for f in fl["flows"] for e in f["examples"]}
    assert d["D1"]["stages"][3]["metrics"]["clamp reason"] == "floor" and d["D1"]["overall"]["V_bid $"] == CFG["vbb"]["min_bid_value"]
    assert d["D2"]["stages"][3]["metrics"]["clamp reason"] == "cap"
    assert d["B1"]["stages"][5]["summary"].startswith("Cancellation")
    assert d["C1"]["stages"][5]["metrics"]["restated V_bid $"] > d["C1"]["stages"][5]["metrics"]["original V_bid $"]
    assert fl["overall_examples"]["examples"] == 8
