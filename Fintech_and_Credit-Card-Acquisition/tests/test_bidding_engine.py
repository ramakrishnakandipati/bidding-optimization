"""Mathematical invariants + latency SLA. Requires trained artefacts (python run_all.py --skip-verify, or the train pipeline)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bidding.circuit_breaker import CircuitBreaker  # noqa: E402
from src.bidding.valuation_engine import PIDPacer, FintechBiddingEngine, shade_bids_torch  # noqa: E402
from src.data.features import CAT_COLS, CONT_COLS, FEATURE_COLS, PROTECTED_COLS  # noqa: E402
from src.models.calibration_and_fairness import adverse_impact_ratio, assert_no_protected_features, ece  # noqa: E402
from src.models.censored_bid_shader import censored_lognormal_nll, lognormal_cdf  # noqa: E402
from src.utils.gpu_utils import load_config  # noqa: E402

CFG = load_config()
REQ = {"publisher_category": "Travel_Rewards", "ssp_id": "ssp_alpha", "ad_slot_position": "above_fold", "device_tier": "high",
       "os_type": "ios", "estimated_liquidity_bucket": "high", "clean_room_match_flag": 1, "hour_of_day": 20, "is_weekend": 0,
       "content_credit_intent_score": 0.72, "in_market_travel_propensity": 0.65, "historical_publisher_approval_index": 0.45}


@pytest.fixture(scope="module")
def engine() -> FintechBiddingEngine:
    e = FintechBiddingEngine.from_artifacts(CFG)
    e.warmup(n=20)
    return e


def test_probabilities_bounded_and_value_identity(engine):
    recs = [dict(REQ, publisher_category=p) for p in ("Travel_Rewards", "Cash_Advance_Subprime", "Mainstream_News")]
    for r in engine.bid_records(recs):
        for k in ("pCTR", "pCVR", "pApproval"):
            assert 0.0 < r[k] <= 1.0
        assert r["expected_bounty"] > 0
        assert r["gross_ev_cpm"] == pytest.approx(1000 * r["pCTR"] * r["pCVR"] * r["pApproval"] * r["expected_bounty"], rel=1e-3)


def test_shaded_bid_never_exceeds_value_and_is_surplus_optimal():
    mu = torch.tensor([3.0, 4.5, 5.0]); sg = torch.tensor([0.3, 0.35, 0.4]); ev = torch.tensor([60.0, 300.0, 40.0])
    b, w, s = shade_bids_torch(mu, sg, ev, 512)
    assert torch.all(b <= ev + 1e-4)
    for i in range(3):                                  # brute-force a much finer grid
        g = torch.linspace(1e-3, float(ev[i]), 20001)
        best = ((ev[i] - g) * lognormal_cdf(g, mu[i], sg[i])).max()
        assert float(s[i]) >= float(best) * 0.995


def test_first_price_shading_leaves_surplus_below_value(engine):
    r = engine.bid_records([REQ])[0]
    assert r["bid_decision"] == "BID"
    assert 0 < r["final_paced_bid_cpm"] <= r["optimal_shaded_bid_cpm"] * 1.3 + 1e-6
    assert r["optimal_shaded_bid_cpm"] < r["gross_ev_cpm"]


def test_adverse_selection_subprime_is_dropped_and_prime_is_bid(engine):
    sub = engine.bid_records([dict(REQ, publisher_category="Cash_Advance_Subprime", estimated_liquidity_bucket="low", clean_room_match_flag=0,
                                   historical_publisher_approval_index=0.03)])[0]
    ok = engine.bid_records([REQ])[0]
    assert sub["pApproval"] < 0.15 < ok["pApproval"]
    assert sub["bid_decision"] == "DROP_UNPROFITABLE" and ok["bid_decision"] == "BID"
    assert sub["gross_ev_cpm"] < ok["gross_ev_cpm"]


def test_pid_raises_lambda_when_overspending_and_lowers_when_underspending():
    over = PIDPacer(1000, 150); under = PIDPacer(1000, 150)
    for h in range(1, 7):
        lo = over.update(h, spend=1000 * h / 24 * 2.0, expected_approvals=0)
        lu = under.update(h, spend=1000 * h / 24 * 0.3, expected_approvals=0)
    assert lo > 0 > lu
    assert -0.25 <= lu and lo <= 3.0


def test_pid_target_ecac_pushes_lambda_up_when_cac_too_high():
    a, b = PIDPacer(1000, 100), PIDPacer(1000, 100)
    la = a.update(12, spend=500, expected_approvals=2.0 * 10)     # eCAC $25 (cheap)
    lb = b.update(12, spend=500, expected_approvals=3.0)          # eCAC ~$167 (too expensive)
    assert lb > la


def test_circuit_breaker_thresholds_and_hard_throttle():
    cb = CircuitBreaker(0.65, 0.40, min_applications=60, window=400, min_expected=5.0)
    cb.record("Personal_Finance", "ssp_alpha", expected=80 * 0.42, observed=80 * 0.42, n_apps=80)
    assert cb.status("Personal_Finance", "ssp_alpha")["status"] == "OK"
    cb.reset(); cb.record("Personal_Finance", "ssp_alpha", 100 * .42, 100 * .42 * .55, 100)           # OE 0.55 -> penalty
    st = cb.status("Personal_Finance", "ssp_alpha")
    assert st["status"] == "PENALTY" and 0.8 < st["multiplier"] < 0.9
    cb.reset(); cb.inject_incentivized_spike("Personal_Finance", "ssp_alpha", 150)                       # bot spike -> throttle
    assert cb.status("Personal_Finance", "ssp_alpha")["status"] == "THROTTLE"
    mult, thr = cb.multipliers(["Personal_Finance", "Travel_Rewards"], ["ssp_alpha", "ssp_beta"])
    assert thr.tolist() == [True, False] and mult[0] == 0.0


def test_engine_returns_throttled_decision_after_spike(engine):
    engine.breaker.reset()
    engine.breaker.inject_incentivized_spike("Travel_Rewards", "ssp_alpha", 200)
    assert engine.bid_records([REQ])[0]["bid_decision"] == "THROTTLED_CIRCUIT_BREAKER"
    engine.breaker.reset()


def test_censored_nll_prefers_true_distribution():
    g = torch.Generator().manual_seed(0)
    z = torch.exp(3.0 + 0.4 * torch.randn(20000, generator=g)); b = torch.exp(3.1 + 0.5 * torch.randn(20000, generator=g))
    won = (b >= z).float(); price = torch.where(won > 0, z, b)
    good = censored_lognormal_nll(torch.full_like(z, 3.0), torch.full_like(z, 0.4), price, won)
    bad = censored_lognormal_nll(torch.full_like(z, 2.0), torch.full_like(z, 0.4), price, won)
    assert good < bad


def test_protected_attribute_excluded_from_features():
    assert not set(PROTECTED_COLS) & (set(FEATURE_COLS) | set(CAT_COLS) | set(CONT_COLS))
    assert assert_no_protected_features(FEATURE_COLS, len(CAT_COLS) + len(CONT_COLS), len(CAT_COLS) + len(CONT_COLS))["passed"]
    assert not assert_no_protected_features(FEATURE_COLS + ["shadow_protected_group"])["passed"]


def test_adverse_impact_ratio_math():
    sel = np.array([1] * 80 + [0] * 20 + [1] * 50 + [0] * 50, dtype=float)
    grp = np.array(["A"] * 100 + ["B"] * 100)
    r = adverse_impact_ratio(sel, grp)
    assert r["air"]["B"] == pytest.approx(0.625) and r["min_air"] < 0.8


def test_ece_zero_for_perfect_calibration():
    rng = np.random.default_rng(0); p = rng.random(200000); y = (rng.random(200000) < p).astype(float)
    assert ece(y, p) < 0.01


def test_single_request_latency_sla(engine):
    ts = []
    for _ in range(200):
        t = time.perf_counter_ns(); engine.bid_records([REQ]); ts.append((time.perf_counter_ns() - t) / 1e6)
    p50, p95 = np.percentile(ts, [50, 95])
    print(f"latency p50={p50:.2f}ms p95={p95:.2f}ms device={engine.fast_device}")
    assert p95 < CFG["api"]["sla_ms"]


def test_batch_scoring_matches_single(engine):
    recs = [dict(REQ, content_credit_intent_score=x) for x in (0.2, 0.5, 0.9)]
    batch = engine.bid_records(recs, device=engine.device)
    single = [engine.bid_records([r], device=engine.device)[0] for r in recs]
    for b, s in zip(batch, single):
        assert b["pApproval"] == pytest.approx(s["pApproval"], rel=1e-3)


def test_trace_stages_are_consistent_with_bid(engine):
    t = engine.trace(REQ)
    b = engine.bid_records([REQ])[0]
    assert t["decision"]["bid_decision"] == b["bid_decision"] == "BID"
    assert t["valuation"]["gross_ev_cpm"] == pytest.approx(b["gross_ev_cpm"], rel=1e-3)
    assert t["shading"]["b_star_cpm"] < t["valuation"]["gross_ev_cpm"] and t["features"]["protected_attributes_used"] is False
    assert engine.trace(REQ, simulate_oe=0.30)["decision"]["bid_decision"] == "THROTTLED_CIRCUIT_BREAKER"
    pen = engine.trace(REQ, simulate_oe=0.55)
    assert pen["breaker"]["status"] == "PENALTY" and pen["decision"]["final_bid_cpm"] < t["decision"]["final_bid_cpm"]
    assert engine.trace(REQ, lam=1.0)["decision"]["final_bid_cpm"] < t["decision"]["final_bid_cpm"]
