"""Unit + integration tests: shadow-price math, parity sensitivity, circuit breakers, GPU tensors, Flask API."""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.gpu_utils import OUT, load_config, get_device, xgb_device
from src.models.demand_shadow_price import nb_cdf_lt, sellout_prob, protection_level
from src.optimizer.capacity_bidder import CapacityBidder, THROTTLE, SUPPRESS, BOOST, STANDARD
from src.optimizer.scenarios import scenario_frame
from src.models.monotonicity_net import MonotoneCVR, disadv_matrix, ctx_matrix

NEEDED = ["models/demand_shadow_price.pt", "models/monotone_pcvr.pt", "models/xgb_pctr.json", "models/xgb_pcvr.json"]


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def bidder(cfg):
    if not all((OUT / p).exists() for p in NEEDED):          # self-sufficient: train quickly if artifacts are missing
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "run_e2e_pipeline.py"), "--quick"], check=True, cwd=ROOT)
    return CapacityBidder.from_artifacts(cfg)


# ----------------------------------------------------------------- device / math
def test_device_selection():
    assert get_device().type == ("cuda" if torch.cuda.is_available() else "cpu")
    assert xgb_device() == ("cuda" if torch.cuda.is_available() else "cpu")


def test_nb_survival_matches_scipy():
    dev = get_device()
    mu = torch.tensor([5.0, 40.0, 120.0], device=dev); a = torch.tensor([0.2, 0.3, 0.1], device=dev)
    k = torch.tensor([3.0, 55.0, 100.0], device=dev)
    got = nb_cdf_lt(k, mu, a).cpu().numpy()
    r = 1 / a.cpu().numpy(); p = r / (r + mu.cpu().numpy())
    exp = stats.nbinom.cdf(k.cpu().numpy() - 1, r, p)
    np.testing.assert_allclose(got, exp, atol=1e-8)


def test_sellout_prob_vectorised_large_batch():
    dev = get_device(); n = 20000
    mu = torch.rand(n, device=dev) * 80 + 1; a = torch.full((n,), 0.25, device=dev); rem = torch.randint(1, 150, (n,), device=dev)
    p = sellout_prob(mu, a, rem, 2.0)
    assert p.shape == (n,) and bool((p >= 0).all() and (p <= 1).all())


def test_protection_level_monotone_in_ratio():
    mu = torch.full((3,), 50.0, dtype=torch.float64); a = torch.full((3,), 0.2, dtype=torch.float64)
    y = protection_level(mu, a, torch.tensor([0.9, 0.5, 0.1], dtype=torch.float64))
    assert y[0] < y[1] < y[2]


# ----------------------------------------------------------------- shadow price monotonicity
def test_shadow_price_increases_and_margin_decreases_with_occupancy(bidder):
    loads = np.linspace(0.10, 0.60, 11)
    f = scenario_frame(capacity=100, load_factor=loads, days=30, demand_ratio=0.9, self_price=200, margin_frac=0.4, gap=0.0)
    r = bidder.score_batch(f)
    assert ((r.sellout_prob > 0.001) & (r.sellout_prob < 0.999)).all(), "test region must be unsaturated"
    assert (np.diff(r.shadow_price.values) > 0).all(), "lambda must strictly rise as inventory falls"
    assert (np.diff(r.incremental_margin.values) < 0).all(), "incremental margin must strictly fall"


def test_incremental_margin_goes_to_zero_when_full(bidder):
    f = scenario_frame(capacity=100, load_factor=[0.3, 0.9, 0.99], days=5, demand_ratio=1.5)
    r = bidder.score_batch(f)
    assert r.incremental_margin.iloc[2] < 0.05 * r.incremental_margin.iloc[0]


def test_stronger_organic_demand_raises_shadow_price(bidder):
    f = scenario_frame(capacity=100, load_factor=0.5, days=30, demand_ratio=np.array([0.4, 0.7, 1.0, 1.4]))
    assert (np.diff(bidder.score_batch(f).shadow_price.values) > 0).all()


# ----------------------------------------------------------------- parity sensitivity
def test_price_gap_strictly_decreases_pcvr_and_suppresses_cpc(bidder):
    gaps = np.linspace(-0.06, 0.12, 40)
    f = scenario_frame(capacity=100, load_factor=0.3, days=45, demand_ratio=0.8, gap=gaps)
    r = bidder.score_batch(f)
    assert (np.diff(r.adj_pcvr.values) < 0).all(), "adj_pcvr must strictly decay with price gap"
    assert (np.diff(r.pcvr_net.values) < 0).all()
    assert (np.diff(r.optimal_cpc.values) <= 1e-12).all(), "CPC must never rise with a larger price disadvantage"
    assert r.optimal_cpc.iloc[-1] < 0.25 * r.optimal_cpc.iloc[gaps.searchsorted(0)]


def test_monotone_net_strict_in_gap_for_all_contexts(bidder):
    rng = np.random.default_rng(0)
    gaps = np.linspace(-0.1, 0.15, 60)
    for _ in range(20):
        base = dict(load_factor=rng.random(), days_to_expiration=rng.integers(0, 90), remaining_units=rng.integers(1, 200),
                    total_capacity=200, vertical="ecommerce_sku" if rng.random() < .5 else "hospitality_room",
                    unit_net_margin=rng.uniform(5, 150), auction_price_rank=2, is_price_leader=0)
        d = pd.DataFrame([base] * len(gaps)); d["price_gap_pct"] = gaps
        z = bidder.mono.predict_logit_df(d).cpu().numpy()
        assert (np.diff(z) < 0).all()


# ----------------------------------------------------------------- guardrails
def test_safety_stock_forces_throttle(bidder):
    f = scenario_frame(capacity=100, load_factor=0.97, days=20, demand_ratio=0.5)   # 3 units left <= safety stock (5)
    r = bidder.score_batch(f)
    assert (r.action == THROTTLE).all() and (r.optimal_cpc == 0).all()
    r1 = bidder.score_single(dict(total_capacity=100, remaining_units=1, days_to_expiration=40, organic_demand_forecast=1,
                                  unit_net_margin=80, self_price=200, lowest_competitor_price=190))
    assert r1["action"] == THROTTLE


def test_high_sellout_prob_throttles(bidder):
    f = scenario_frame(capacity=100, load_factor=0.7, days=60, demand_ratio=2.0)
    r = bidder.score_batch(f); assert r.sellout_prob.iloc[0] >= 0.85 and r.action.iloc[0] == THROTTLE


def test_other_actions_fire(bidder):
    boost = bidder.score_batch(scenario_frame(capacity=100, load_factor=0.2, days=6, demand_ratio=0.4, gap=0.0))
    assert boost.action.iloc[0] == BOOST and boost.bid_modifier_pct.iloc[0] > 0
    sup = bidder.score_batch(scenario_frame(capacity=100, load_factor=0.3, days=40, demand_ratio=0.6, gap=0.08))
    assert sup.action.iloc[0] == SUPPRESS and sup.optimal_cpc.iloc[0] == 0
    std = bidder.score_batch(scenario_frame(capacity=100, load_factor=0.3, days=45, demand_ratio=0.6, gap=-0.02))
    assert std.action.iloc[0] == STANDARD


def test_boost_capped_by_net_margin(bidder):
    f = scenario_frame(capacity=100, load_factor=0.1, days=3, demand_ratio=0.3, gap=-0.05)
    r = bidder.score_batch(f); d = bidder.prepare(f)
    cap = bidder.b["max_cpc_frac_of_margin"] * r.adj_pcvr * d["unit_net_margin"] * (1 - bidder.e["base_cannibalization"])
    assert r.action.iloc[0] == BOOST and r.optimal_cpc.iloc[0] <= cap.iloc[0] + 1e-9


def test_webhook_override_throttles_then_restock_clears(bidder):
    item = dict(item_id=4242, total_capacity=100, remaining_units=60, days_to_expiration=30, organic_demand_forecast=15,
                unit_net_margin=80, self_price=200, lowest_competitor_price=200)
    assert bidder.score_single(item)["action"] != THROTTLE
    bidder.overrides.set(4242, None, "throttle")
    assert bidder.score_single(item)["action"] == THROTTLE
    bidder.overrides.clear(4242); assert bidder.score_single(item)["action"] != THROTTLE
    bidder.overrides.set(4242, None, "reduce", units=58)           # group booking leaves 2 units
    assert bidder.score_single(item)["action"] == THROTTLE
    bidder.overrides.clear()


# ----------------------------------------------------------------- serving paths
def test_single_and_batch_agree(bidder):
    f = scenario_frame(capacity=120, load_factor=[0.2, 0.5, 0.7], days=[10, 30, 60], gap=[0.0, 0.02, -0.03])
    rb = bidder.score_batch(f)
    for i in range(len(f)):
        rs = bidder.score_single({k: f[k].iloc[i] for k in f.columns})
        assert rs["action"] == rb.action.iloc[i]
        assert rs["optimal_cpc"] == pytest.approx(rb.optimal_cpc.iloc[i], rel=2e-3, abs=2e-3)


def test_single_latency_under_5ms(bidder):
    item = dict(total_capacity=100, remaining_units=40, days_to_expiration=12, organic_demand_forecast=25, unit_net_margin=80,
                self_price=200, lowest_competitor_price=198)
    for _ in range(10): bidder.score_single(item)
    ts = []
    for _ in range(100):
        t = time.perf_counter(); bidder.score_single(item); ts.append((time.perf_counter() - t) * 1e3)
    assert np.percentile(ts, 50) < 5.0, f"p50 {np.percentile(ts, 50):.2f} ms"


def test_batch_10k_and_50k(bidder):
    base = scenario_frame(capacity=100, load_factor=np.random.default_rng(1).random(50000) * 0.95, days=20, gap=0.0)
    for n in (10000, 50000):
        r = bidder.score_batch(base.iloc[:n]); assert len(r) == n and r.optimal_cpc.notna().all()


# ----------------------------------------------------------------- Flask API
@pytest.fixture(scope="module")
def client(cfg, bidder):
    from src.api.app import create_app
    app = create_app(cfg, bidder); app.testing = True
    return app.test_client()


SINGLE = dict(item_id=7, vertical="hospitality_room", total_capacity=100, remaining_units=40, days_to_expiration=12,
              organic_demand_forecast=25, unit_net_margin=80, self_price=200, lowest_competitor_price=198, second_lowest_price=205)


def test_health(client):
    r = client.get("/health"); j = r.json
    assert r.status_code == 200 and j["status"] == "ok" and j["device"] in ("cuda", "cpu") and "models" in j and "vram_total_gb" in j


def test_api_single(client):
    r = client.post("/api/v1/bid/single", json=SINGLE); j = r.json
    assert r.status_code == 200
    for k in ("shadow_price", "incremental_margin", "adj_pcvr", "optimal_cpc", "bid_modifier_pct", "action", "sellout_prob"):
        assert k in j
    assert j["action"] in (THROTTLE, SUPPRESS, BOOST, STANDARD)
    assert client.post("/api/v1/bid/single", json={"total_capacity": 5}).status_code == 400
    assert client.post("/api/v1/bid/single", json={**SINGLE, "remaining_units": 500}).status_code == 400


def test_api_batch(client):
    items = [{**SINGLE, "item_id": i, "remaining_units": 5 + (i % 90)} for i in range(2000)]
    r = client.post("/api/v1/bid/batch", json={"items": items}); j = r.json
    assert r.status_code == 200 and j["n"] == 2000 and len(j["results"]) == 2000 and sum(j["action_counts"].values()) == 2000
    assert client.post("/api/v1/bid/batch", json={"items": []}).status_code == 400
    assert client.post("/api/v1/bid/batch", json={"items": [{"self_price": 1}]}).status_code == 400


def test_api_webhook_and_effect(client):
    item = {**SINGLE, "item_id": 777, "remaining_units": 70, "organic_demand_forecast": 10}
    assert client.post("/api/v1/bid/single", json=item).json["action"] != THROTTLE
    r = client.post("/api/v1/webhook/inventory-alert", json={"item_id": 777, "event_type": "stockout"})
    assert r.status_code == 200 and r.json["status"] == "applied"
    assert client.post("/api/v1/bid/single", json=item).json["action"] == THROTTLE
    assert client.post("/api/v1/webhook/inventory-alert", json={"item_id": 777, "event_type": "restock"}).status_code == 200
    assert client.post("/api/v1/bid/single", json=item).json["action"] != THROTTLE
    assert client.post("/api/v1/webhook/inventory-alert", json={"item_id": 1, "event_type": "bogus"}).status_code == 400


def test_api_metrics_and_docs(client):
    r = client.get("/api/v1/metrics/summary"); assert r.status_code == 200 and "plots" in r.json
    assert client.get("/metrics").status_code == 200
    assert client.get("/apidocs/").status_code == 200
    spec = client.get("/apispec_1.json").json
    assert "/api/v1/bid/single" in spec["paths"] and "/health" in spec["paths"]


# ----------------------------------------------------------------- end-to-end flows
@pytest.fixture(scope="module")
def flows_report(cfg, bidder):
    from src.evaluation.flows import build_flows
    return build_flows(cfg, bidder, save=False)


def test_flows_structure(flows_report):
    r = flows_report
    assert [f["id"] for f in r["flows"]] == list("ABCDE")
    for f in r["flows"]:
        assert len([e for e in f["examples"] if "stages" in e]) == 2, f"flow {f['id']} needs 2 examples"
        for e in f["examples"]:
            assert [s["stage"] for s in e["stages"]] == r["stages"]
            assert all(s["checks"] for s in e["stages"]) and e["checks_total"] > 0
    assert r["overall"]["examples"] == 10 and set(r["overall"]["per_stage_checks"]) == set(r["stages"])


def test_flows_metrics_are_meaningful(flows_report):
    f = {x["id"]: x for x in flows_report["flows"]}
    for k in "ABCD":
        m = f[k]["metrics"]
        assert m["segment_rows"] > 100 and m["guardrail_hit_rate"] > 0.5 and m["pcvr_mae"] < 0.04
        assert m["incremental_net_margin_delta_vs_static"] > 0, f"flow {k} should beat Static ROAS on incremental margin"
    assert f["E"]["metrics"]["probes_throttled"] == f["E"]["metrics"]["probes_total"] == 2
    assert flows_report["overall"]["checks_passed"] >= 0.9 * flows_report["overall"]["checks_total"]


def test_flow_e_leaves_no_overrides(flows_report, bidder):
    assert not [o for o in bidder.overrides.active() if o["item_id"] >= 10 ** 9]


def test_api_flows(client):
    r = client.get("/api/v1/flows?id=C&series=true"); assert r.status_code == 200
    j = r.json; assert [f["id"] for f in j["flows"]] == ["C"] and "series" in j["flows"][0]["examples"][0] and "overall" in j
    assert "series" not in client.get("/api/v1/flows?id=A").json["flows"][0]["examples"][0]
    assert client.get("/api/v1/flows?id=Z").status_code == 404


def test_model_flow_comparison(cfg, bidder):
    from src.evaluation.model_flow_comparison import build_model_flow_comparison
    r = build_model_flow_comparison(cfg, bidder, save=False)
    assert set(r["flows"]) == {"A", "B", "C", "D", "ALL"}
    for k, v in r["flows"].items():
        assert v["pcvr"]["Blended (production)"]["mae_vs_true"] < v["pcvr"]["Static item-mean"]["mae_vs_true"], f"flow {k}: blended must beat the static baseline"
        assert v["demand"]["NB demand net"]["sellout_brier"] <= v["demand"]["Poisson-on-forecast"]["sellout_brier"] + 1e-9
    sp = r["model_properties"]
    assert sp["strictly_decreasing_in_stock_pct"]["Monotone NN"] == 100.0 and sp["strictly_decreasing_in_stock_pct"]["Blended (production)"] == 100.0
    assert sp["non_increasing_in_gap_pct"]["XGBoost"] == 100.0
