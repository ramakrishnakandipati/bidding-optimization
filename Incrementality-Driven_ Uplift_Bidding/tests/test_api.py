import time
import pytest

from src.bidding.presets import PRESETS, EXPECTED

pytestmark = pytest.mark.skipif(
    not (__import__("pathlib").Path(__file__).resolve().parents[1] / "output/trained_models/model_registry.json").exists(),
    reason="run python run_pipeline.py first")


@pytest.fixture(scope="module")
def client():
    from src.api.app import app, get_engine
    get_engine()
    return app.test_client()


def test_health(client):
    r = client.get("/health").get_json()
    assert r["status"] == "ok" and r["models_ready"] and set(r["models_loaded"]) == {"x_learner", "dr_learner", "dragonnet"}
    assert "gpu" in r and "cuda_available" in r


@pytest.mark.parametrize("name,expected", list(zip(PRESETS, EXPECTED)))
def test_bid_presets(client, name, expected):
    r = client.post("/api/v1/bid", json={**PRESETS[name], "allow_holdout": False})
    j = r.get_json()
    assert r.status_code == 200 and j["decision"] == expected
    for k in ("quadrant", "p0_organic", "tau_raw", "tau_calibrated", "expected_incremental_value",
              "recommended_cpm_bid", "shaded_cpm_bid", "latency_ms", "request_id"):
        assert k in j
    if expected != "BID":
        assert j["shaded_cpm_bid"] == 0.0
    else:
        assert 0 < j["shaded_cpm_bid"] <= j["recommended_cpm_bid"]


def test_bid_validation(client):
    assert client.post("/api/v1/bid", json={"hour_of_day": 99}).status_code == 400
    assert client.post("/api/v1/bid/batch", json={"requests": []}).status_code == 400


def test_latency_contract(client):
    body = {**list(PRESETS.values())[1], "allow_holdout": False}
    client.post("/api/v1/bid", json=body)
    lat = []
    for _ in range(30):
        t = time.perf_counter()
        r = client.post("/api/v1/bid", json=body)
        lat.append((time.perf_counter() - t) * 1000)
    lat.sort()
    assert lat[len(lat) // 2] < 10.0, f"median latency {lat[len(lat)//2]:.2f}ms"


def test_ghost_holdout_rate(client):
    from src.api.app import get_engine
    eng = get_engine()
    old = eng.b["ghost_epsilon"]
    eng.b["ghost_epsilon"] = 0.5
    try:
        rows = [{**list(PRESETS.values())[1]}] * 200
        res = client.post("/api/v1/bid/batch", json={"requests": rows, "allow_holdout": True}).get_json()
        c = res["decision_counts"]
        assert 60 < c.get("GHOST_HOLDOUT", 0) < 140 and c.get("GHOST_HOLDOUT", 0) + c.get("BID", 0) == 200
    finally:
        eng.b["ghost_epsilon"] = old


def test_batch_simulate_metrics_logs(client):
    rows = [{**p} for p in PRESETS.values()]
    r = client.post("/api/v1/bid/batch", json={"requests": rows, "allow_holdout": False}).get_json()
    assert r["n"] == 4 and set(r["decision_counts"]) == set(EXPECTED)
    s = client.post("/api/v1/simulate", json={"budget": 5000}).get_json()
    assert len(s["policies"]) == 3 and s["summary"]["iROAS_lift_pct"] > 0
    assert client.post("/api/v1/simulate", json={"budget": 5}).status_code == 400
    m = client.get("/api/v1/metrics").get_json()
    assert {"model_comparison", "policy_simulation_report"} <= set(m)
    assert client.get("/api/v1/metrics?name=nope").status_code == 404
    lg = client.get("/api/v1/logs?n=5").get_json()
    assert lg and {"request_id", "decision", "latency_ms"} <= set(lg[-1])


def test_flow_report_endpoint(client):
    r = client.get("/api/v1/flows")
    if r.status_code == 404:
        pytest.skip("flow_report.json not generated")
    rep = r.get_json()
    assert [f["id"] for f in rep["flows"]] == list("ABCDE")
    for f in rep["flows"]:
        assert len(f["examples"]) >= 2 and f["flow_metrics"]["n_rows"] > 0
        for ex in f["examples"]:
            assert [s["id"] for s in ex["stages"]] == [1, 2, 3, 4, 5, 6] and "verdict" in ex["overall"]
    assert rep["overall"]["checks_passed"] == rep["overall"]["checks_total"]
    assert rep["overall"]["latency"]["p50_ms"] < 10
    one = client.get("/api/v1/flows?flow=c").get_json()
    assert one["flow"]["id"] == "C" and client.get("/api/v1/flows?flow=Z").status_code == 404
