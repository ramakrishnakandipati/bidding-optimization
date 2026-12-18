"""Unit + integration tests: solver constraints/KKT, curves, guardrails, RL env, Flask API."""
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.device import load_config, get_device, seed_everything  # noqa: E402
from src.data.synthetic_generator import generate  # noqa: E402
from src.models import response_curves as rc, portfolio_solver as ps  # noqa: E402
from src.models.auction_env import VecAuctionEnv, PacingGymEnv, build_campaign_stats, slew_clamp  # noqa: E402
from src.models.rl_pacing_agent import PIDController, GuardrailLayer, pacing_ctx  # noqa: E402

CFG = load_config(); DEV = get_device()
S = CFG["solver"]; NAMES = CFG["data"]["channels"]; SB = [S["channel_share"][n] for n in NAMES]


@pytest.fixture(scope="module")
def world():
    seed_everything(1)
    df, camp, tens = generate(CFG, n_campaigns=120, seed=3)
    cs, _ = rc.fit_curves(tens["bid"][:, :48], tens["rev_d"][:, :48], tens["cost_d"][:, :48], DEV, epochs=300, lbfgs_iters=10)
    return dict(df=df, camp=camp, tens=tens, cs=cs, ch=camp.channel_id.values, B=0.5 * float(camp.spend0.sum()) * 1.5)


# ---------------------------------------------------------------- curves
def test_curve_fit_quality(world):
    camp = world["camp"]
    truth = dict(vmax=camp.vmax.values, K=camp.K.values, gamma=camp.gamma.values, c=camp.spend0.values / camp.b0.values ** camp.eta.values, eta=camp.eta.values)
    grid = (np.linspace(0.4, 2.5, 8)[None] * camp.b0.values[:, None]).astype(np.float32)
    q = rc.fit_quality(world["cs"], truth, grid)
    assert q["revenue_mape"] < 0.10 and q["cost_mape"] < 0.10


def test_analytic_derivatives_match_autograd(world):
    cs = world["cs"]
    b = torch.full((cs.n,), 1.3, device=cs.vmax.device, requires_grad=True)
    gr, = torch.autograd.grad(cs.revenue(b).sum(), b)
    gc, = torch.autograd.grad(cs.cost(b).sum(), b)
    assert torch.allclose(gr, cs.d_revenue(b.detach()), rtol=1e-3, atol=1e-3)
    assert torch.allclose(gc, cs.d_cost(b.detach()), rtol=1e-3, atol=1e-3)


def test_mroas_monotone_decreasing(world):
    cs = world["cs"].to(DEV)
    bs = torch.linspace(0.1, 10, 50, device=DEV)[:, None]
    m = cs.mroas(bs)
    assert bool((m[1:] <= m[:-1] + 1e-6).all())


# ---------------------------------------------------------------- solver
def test_dual_budget_constraint_and_mroas_equalisation(world):
    r = ps.dual_bisection_solve(world["cs"], world["B"], S["bid_min"], S["bid_max"])
    assert r["total_cost"] <= world["B"] * (1 + 1e-9)
    assert r["total_cost"] >= world["B"] * (1 - 1e-5)                      # budget is binding
    k = ps.kkt_report(world["cs"], r, world["ch"], 3)
    assert k["mroas_cv_interior"] < 1e-6                                   # mROAS equalised at lambda*
    assert k["stationarity_max_rel"] < 1e-6 and k["bound_sign_conditions_ok"]


def test_dual_beats_baseline(world):
    r = ps.dual_bisection_solve(world["cs"], world["B"], S["bid_min"], S["bid_max"])
    base = ps.baseline_scaled_bids(world["cs"], world["camp"].b0.values, world["B"], S["bid_min"], S["bid_max"])
    assert r["total_revenue"] >= base["total_revenue"]


def test_primal_dual_respects_budget_bounds_and_shares(world):
    sb = [[0.10, 0.30], [0.10, 0.30], [0.40, 0.80]]                        # forces a non-trivial reallocation
    r = ps.primal_dual_solve(world["cs"], world["B"], world["ch"], 3, sb, bmin=S["bid_min"], bmax=S["bid_max"], iters=3000)
    assert r["total_cost"] <= world["B"] * (1 + 1e-9)
    b = r["b"]; assert float(b.min()) >= S["bid_min"] - 1e-9 and float(b.max()) <= S["bid_max"] + 1e-9
    k = ps.kkt_report(world["cs"], r, world["ch"], 3, sb)
    assert k["channel_share_violation"] < 1e-3
    free = ps.dual_bisection_solve(world["cs"], world["B"], S["bid_min"], S["bid_max"])
    assert r["total_revenue"] <= free["total_revenue"] * (1 + 1e-9)       # constraints can only cost revenue


def test_roas_floor_constraint(world):
    r0 = ps.dual_bisection_solve(world["cs"], world["B"], S["bid_min"], S["bid_max"])
    floor = 1.02 * r0["total_revenue"] / r0["total_cost"]
    r = ps.primal_dual_solve(world["cs"], world["B"], world["ch"], 3, None, roas_floor=floor, bmin=S["bid_min"], bmax=S["bid_max"], iters=2500)
    assert r["total_cost"] <= world["B"] * (1 + 1e-9)
    assert r["total_revenue"] / r["total_cost"] >= r0["total_revenue"] / r0["total_cost"] * 0.999   # moves toward higher ROAS


def test_solver_non_binding_budget_goes_to_cap(world):
    r = ps.dual_bisection_solve(world["cs"], 1e9, S["bid_min"], S["bid_max"])
    assert r["lambda"] == 0.0 and torch.allclose(r["b"], torch.full_like(r["b"], S["bid_max"]).to(r["b"].device).double())


# ---------------------------------------------------------------- guardrails
def _ctx(n=64, **kw):
    d = DEV; g = GuardrailLayer(CFG); g.reset(n, d)
    base = dict(a_agent=torch.rand(n, device=d) * 1.8 + 0.2, a_pid=torch.ones(n, device=d), prev_alpha=torch.full((n,), 1.0, device=d),
                cpc_ratio=torch.ones(n, device=d), cum=torch.full((n,), 10.0, device=d), B=torch.full((n,), 100.0, device=d), last_spend=torch.full((n,), 1.0, device=d))
    base.update(kw); return g, base


def test_slew_rate_clamp():
    g, kw = _ctx()
    a, pause, flags = g.apply(**kw)
    assert float((a - kw["prev_alpha"]).abs().max()) <= CFG["guardrails"]["slew"] + 1e-6
    assert float(a.min()) >= CFG["env"]["alpha_min"] - 1e-6 and float(a.max()) <= CFG["env"]["alpha_max"] + 1e-6
    assert bool(flags["slew"].any())
    assert float((slew_clamp(torch.tensor([2.0]), torch.tensor([1.0]), 0.15, 0.2, 2.0) - 1.15).abs()) < 1e-6


def test_circuit_breaker_trips_at_102pct():
    g, kw = _ctx(cum=torch.full((64,), 102.0, device=DEV))
    _, pause, flags = g.apply(**kw)
    assert bool(pause.all()) and bool(flags["breaker"].all())
    g, kw = _ctx(cum=torch.full((64,), 50.0, device=DEV))
    assert not bool(g.apply(**kw)[1].any())


def test_cpc_3sigma_triggers_pid_fallback_and_recovers():
    n = 8
    g, kw = _ctx(n, a_agent=torch.full((n,), 1.5, device=DEV), a_pid=torch.full((n,), 1.05, device=DEV), cpc_ratio=torch.full((n,), 2.0, device=DEV))
    a, _, flags = g.apply(**kw)
    assert bool(flags["fallback"].all()) and bool(torch.allclose(a, torch.full((n,), 1.05, device=DEV), atol=1e-6))   # PID value (inside slew band)
    kw["cpc_ratio"] = torch.ones(n, device=DEV)
    for _ in range(CFG["guardrails"]["fallback_recover_steps"]):
        _, _, flags = g.apply(**kw)
    assert not bool(flags["fallback"].any())                                # recovers after calm steps


def test_circuit_breaker_pauses_env_spend(world):
    env = VecAuctionEnv(CFG, DEV); st = build_campaign_stats(world["df"], world["camp"]); gen = torch.Generator(device=DEV); gen.manual_seed(0)
    scn = env.make_scenarios(st, world["tens"]["profiles"], 16, gen); env.reset(scn)
    _, _, _, info = env.step(torch.ones(16, device=DEV), torch.ones(16, dtype=torch.bool, device=DEV))
    assert float(info["spend"].sum()) == 0.0


# ---------------------------------------------------------------- environment / RL
def _scn(world, n, seed, stress=False):
    env = VecAuctionEnv(CFG, DEV); st = build_campaign_stats(world["df"], world["camp"]); gen = torch.Generator(device=DEV); gen.manual_seed(seed)
    return env, env.make_scenarios(st, world["tens"]["profiles"], n, gen, stress=stress)


def test_env_shapes_determinism_and_hard_cap(world):
    outs = []
    for _ in range(2):
        env, scn = _scn(world, 32, 5); o = env.reset(scn); assert o.shape == (32, 9)
        for _t in range(96): o, r, done, info = env.step(torch.ones(32, device=DEV))
        assert done and r.shape == (32,)
        outs.append(env.cum.clone())
        assert float((env.cum / scn["B"]).max()) <= CFG["guardrails"]["breaker_mult"] + 1e-5          # platform hard stop
    assert torch.equal(outs[0], outs[1])


def test_pid_prevents_early_exhaustion_vs_unpaced(world):
    env, scn = _scn(world, 256, 11); res = {}
    for name in ("unpaced", "pid"):
        pid = PIDController(CFG); pid.reset(256, DEV); env.reset(scn)
        for _t in range(96): env.step(torch.ones(256, device=DEV) if name == "unpaced" else pid.act(**pacing_ctx(env)))
        res[name] = env.metrics()
    assert float(res["pid"]["early"].mean()) < float(res["unpaced"]["early"].mean())
    assert float(res["pid"]["value"].mean()) > float(res["unpaced"]["value"].mean())


def test_policy_multiplier_slew_in_env(world):
    env, scn = _scn(world, 16, 2); env.reset(scn); prev = torch.ones(16, device=DEV); rng = torch.Generator(device=DEV).manual_seed(0)
    for _t in range(30):
        _, _, _, info = env.step(torch.rand(16, device=DEV, generator=rng) * 1.8 + 0.2)
        assert float((info["alpha"] - prev).abs().max()) <= CFG["guardrails"]["slew"] + 1e-6; prev = info["alpha"]


def test_gymnasium_wrapper(world):
    st = build_campaign_stats(world["df"], world["camp"])
    e = PacingGymEnv(CFG, st, world["tens"]["profiles"], device=str(DEV)); o, _ = e.reset(seed=1); assert o.shape == (9,)
    done, n = False, 0
    while not done:
        o, r, done, trunc, info = e.step(np.array([0.8])); n += 1
    assert n == 96


# ---------------------------------------------------------------- API
@pytest.fixture(scope="module")
def client():
    from src.api.app import create_app
    from src.utils.runtime import Runtime
    rt = Runtime()
    if not rt.ready: pytest.skip("run run_e2e_pipeline.py first")
    return create_app(rt).test_client()


def test_api_health(client):
    j = client.get("/health").get_json()
    assert j["status"] == "ok" and "cuda" in j and "device_name" in j and "versions" in j and j["latency_ms"] >= 0


def test_api_optimize_respects_budget(client):
    r = client.post("/api/v1/portfolio/optimize", json={"total_budget": 40000, "method": "primal_dual"}); j = r.get_json()
    assert r.status_code == 200 and j["expected_cost"] <= 40000 * (1 + 1e-9) and j["lambda_star"] > 0
    assert abs(sum(c["budget"] for c in j["channel_allocations"]) - j["expected_cost"]) < 1e-3 * j["expected_cost"]
    assert j["revenue_lift_pct"] > 0 and "latency_ms" in j
    r2 = client.post("/api/v1/portfolio/optimize", json={"total_budget": 40000, "method": "dual"}).get_json()
    assert r2["kkt"]["mroas_cv_interior"] < 1e-6


def test_api_optimize_validation(client):
    assert client.post("/api/v1/portfolio/optimize", json={"total_budget": -5}).status_code == 400
    assert client.post("/api/v1/portfolio/optimize", json={"total_budget": 100, "channel_share": {"Paid Search": [0.9, 0.1]}}).status_code == 400
    r = client.post("/api/v1/portfolio/optimize", data="notjson", content_type="text/plain")
    assert r.status_code == 400 and r.get_json()["error"]["type"] == "validation_error"


def test_api_pacing_step_and_guardrails(client):
    base = {"campaign_id": 3, "step": 40, "spent_to_date": 80.0, "daily_budget": 200.0, "live_cpc": 0.18, "base_bid": 1.07, "prev_alpha": 0.9}
    j = client.post("/api/v1/pacing/step", json=base).get_json()
    assert 0.2 <= j["alpha"] <= 2.0 and abs(j["alpha"] - 0.9) <= 0.15 + 1e-6 and abs(j["effective_bid"] - 1.07 * j["alpha"]) < 1e-6
    assert set(j["flags"]) == {"cpc_3sigma_fallback_to_pid", "circuit_breaker", "slew_clamped"} and j["fallback_active"] is False
    spike = client.post("/api/v1/pacing/step", json={**base, "live_cpc": 0.45}).get_json()
    assert spike["fallback_active"] is True and spike["controller"] == "PID(fallback)"
    over = client.post("/api/v1/pacing/step", json={**base, "spent_to_date": 205.0}).get_json()
    assert over["flags"]["circuit_breaker"] is True and over["alpha"] == 0.0 and over["effective_bid"] == 0.0
    assert client.post("/api/v1/pacing/step", json={"campaign_id": 3}).status_code == 400
    assert client.post("/api/v1/pacing/step", json={**base, "step": 200}).status_code == 400
    assert client.post("/api/v1/pacing/step", json={**base, "campaign_id": 99999}).status_code == 400


def test_api_simulate_day(client):
    j = client.post("/api/v1/simulate/day", json={"campaign_id": 3, "daily_budget": 200, "cpc_spike": True, "seed": 1}).get_json()
    assert set(j["policies"]) >= {"Unpaced", "Linear", "PID"} and len(j["s_star"]) == 96
    for p, v in j["policies"].items():
        assert len(v["trace"]["cum"]) == 96 and v["budget_utilization_pct"] <= 102.5
    assert j["policies"]["PID"]["value"] >= j["policies"]["Unpaced"]["value"] * 0.9


def test_api_json_errors(client):
    r = client.get("/nope"); assert r.status_code == 404 and r.get_json()["error"]["type"] == "not_found"
    assert client.get("/api/v1/portfolio/optimize").status_code == 405


# ---------------------------------------------------------------- end-to-end flows
def test_flows_report_structure_and_api(client):
    j = client.get("/api/v1/flows").get_json()
    assert [f["id"] for f in j["flows"]] == list("ABCDE")
    seen = set()
    for f in j["flows"]:
        assert len(f["examples"]) >= 2
        for e in f["examples"]:
            assert set(e["stages"]) == {"1_curves", "2_forecast", "3_allocation", "4_pacing", "5_outcome"}
            assert e["checks_total"] >= 8 and "series" not in e
            seen.add(e["campaign_id"])
            assert e["stages"]["3_allocation"]["portfolio_cost"] <= e["stages"]["3_allocation"]["total_budget"] * (1 + 1e-9)
            assert e["stages"]["4_pacing"]["sac_max_spend_pct_of_budget"] <= 102.01
        assert "end_to_end_lift_pct" in f["flow_metrics"]
    assert len(seen) == 10                                                  # distinct campaigns
    o = j["overall"]
    assert o["checks_total"] > 100 and o["checks_passed"] / o["checks_total"] > 0.9 and "portfolio" in o and "latency" in o
    assert client.get("/api/v1/flows?id=B&series=true").get_json()["flows"][0]["examples"][0]["series"]["traces"]
    assert client.get("/api/v1/flows?id=Z").status_code == 404
