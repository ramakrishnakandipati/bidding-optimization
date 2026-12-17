"""Flask endpoint tests: schema, validation errors, batch limits and SLA latency."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.app import create_app  # noqa: E402

REQ = {"searched_destination": "Miami", "days_to_checkin": 6, "loyalty_tier": "Gold", "exchange": "Magnite",
       "ad_slot_size": "native", "device_os": "iOS", "hour_of_day": 20, "creative_type": "DynamicRate"}


@pytest.fixture(scope="module")
def client():
    return create_app(warmup=True).test_client()


def test_health(client):
    j = client.get("/health").get_json()
    assert j["status"] == "ok" and "device" in j and "vram_allocated_mb" in j and "valuation" in j["models"]


def test_bid_schema_and_math(client):
    r = client.post("/api/v1/bid", json={"bid_request": REQ, "target_roas": 4.0})
    assert r.status_code == 200
    j = r.get_json()
    for k in ("pctr", "pcvr", "pctcvr", "predicted_booking_value", "unshaded_cpm", "shaded_bid_cpm", "shading_ratio_pct",
              "expected_surplus_cpm", "predicted_win_prob", "clearing_price_quantiles", "latency_breakdown_ms"):
        assert k in j
    assert j["pctcvr"] == pytest.approx(j["pctr"] * j["pcvr"], rel=1e-4)
    assert j["shaded_bid_cpm"] <= j["unshaded_cpm"] + 1e-6
    q = j["clearing_price_quantiles"]
    assert q["p10"] < q["p50"] < q["p90"]
    assert set(j["latency_breakdown_ms"]) == {"feature_ms", "valuation_ms", "shading_ms", "total_ms"}


def test_bid_validation(client):
    assert client.post("/api/v1/bid", json={}).status_code == 400
    assert client.post("/api/v1/bid", json={"bid_request": {"days_to_checkin": "soon"}}).status_code == 400
    assert client.post("/api/v1/bid", json={"bid_request": REQ, "alpha": 3}).status_code == 400
    assert client.post("/api/v1/bid", data="not json", content_type="text/plain").status_code == 400


def test_roas_and_alpha_controls(client):
    lo = client.post("/api/v1/bid", json={"bid_request": REQ, "target_roas": 2.0, "max_cpm_cap": 1e4}).get_json()
    hi = client.post("/api/v1/bid", json={"bid_request": REQ, "target_roas": 8.0, "max_cpm_cap": 1e4}).get_json()
    assert lo["unshaded_cpm"] > hi["unshaded_cpm"]
    truth = client.post("/api/v1/bid", json={"bid_request": REQ, "alpha": 0.0, "max_cpm_cap": 1e4}).get_json()
    assert truth["shaded_bid_cpm"] == pytest.approx(truth["unshaded_cpm"], rel=1e-3)


def test_batch(client):
    r = client.post("/api/v1/batch_bid", json={"requests": [REQ] * 1500})
    j = r.get_json()
    assert r.status_code == 200 and j["n"] == 1500 and len(j["bids"]["shaded_bid_cpm"]) == 1500
    assert j["throughput_imps_per_sec"] > 0
    assert client.post("/api/v1/batch_bid", json={"requests": [REQ] * 5001}).status_code == 400
    assert client.post("/api/v1/batch_bid", json={"requests": []}).status_code == 400


def test_simulate_and_metrics(client):
    j = client.post("/api/v1/simulate_auction", json={"n_impressions": 1000}).get_json()
    s = j["strategies"]
    assert set(s) == {"A_static_segment", "B_unshaded_dcnv2", "C_dcnv2_bid_shading"}
    assert s["C_dcnv2_bid_shading"]["total_spend"] < s["B_unshaded_dcnv2"]["total_spend"]
    assert client.post("/api/v1/simulate_auction", json={"n_impressions": 5}).status_code == 400
    m = client.get("/api/v1/metrics").get_json()
    assert "live_latency_ms" in m and "offline" in m


def test_single_request_sla_latency(client):
    lat = [client.post("/api/v1/bid", json={"bid_request": REQ}).get_json()["latency_breakdown_ms"]["total_ms"] for _ in range(200)]
    assert np.percentile(lat, 99) < 10.0, f"p99={np.percentile(lat, 99):.2f}ms exceeds 10ms RTB SLA"


def test_swagger_served(client):
    assert client.get("/apidocs/").status_code == 200
    assert "/api/v1/bid" in client.get("/apispec_1.json").get_json()["paths"]
