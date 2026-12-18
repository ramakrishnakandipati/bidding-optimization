import json
import numpy as np
import pandas as pd
import pytest
import torch

from src.data.ghost_ad_generator import FEATURES, QUADRANTS
from src.evaluation import uplift_metrics as um
from src.models.calibrator import CATECalibrator
from src.models.neural_uplift import DragonNet, DragonNetCUDA, dragon_loss
from src.utils.device import get_device


def test_device_detection():
    dev = get_device()
    assert dev.type == ("cuda" if torch.cuda.is_available() else "cpu")


def test_generator_quadrants_and_balance(small_data):
    df, splits = small_data
    share = df.quadrant.value_counts(normalize=True)
    assert abs(share["SURE_THING"] - .20) < .02 and abs(share["SLEEPING_DOG"] - .10) < .02
    assert abs(df.treatment.mean() - .85) < .01
    st, pe, lc, sd = (df[df.quadrant == q] for q in QUADRANTS)
    assert (st.p0_true > .35).all() and st.tau_true.abs().max() < .01
    assert pe.tau_true.between(.04, .14).all() and pe.p0_true.between(.05, .20).all()
    assert (lc.p0_true < .03).all() and (lc.tau_true == 0).all()
    assert (sd.ad_impressions_7d > 6).all() and sd.tau_true.between(-.08, -.01).all()
    assert sum(len(v) for v in splits.values()) == len(df)


def test_qini_math_hand_checkable():
    # perfect ranking on a tiny deterministic example
    t = np.array([1, 1, 0, 0]); y = np.array([1, 0, 0, 0]); tau = np.array([.9, .1, .2, .0])
    x, q = um.qini_curve(tau, t, y)
    # order: idx0(T,Y=1), idx2(C,Y=0), idx1(T,Y=0), idx3(C,Y=0)
    assert np.allclose(x, [0, .25, .5, .75, 1.0])
    assert np.allclose(q, [0, 0, 1.0, 1.0, 1.0])  # k=1 has no control yet -> 0; then Yt - Yc*nt/nc
    assert um.uplift_at_k(tau, t, y, .5) == pytest.approx(1.0)


def test_qini_random_scores_near_zero_and_oracle_positive(small_data):
    df, _ = small_data
    rng = np.random.default_rng(0)
    t, y = df.treatment.values, df.converted.values
    assert abs(um.qini_coefficient(rng.normal(size=len(df)), t, y)) < .003
    assert um.qini_coefficient(df.tau_true.values, t, y) > .005


def test_calibrator_monotone_and_reduces_error(small_data):
    df, s = small_data
    va = s["val"]
    noisy = va.tau_true.values * 2.5 + 0.05
    cal = CATECalibrator(n_bins=10).fit(noisy, va.treatment.values, va.converted.values)
    grid = np.linspace(noisy.min(), noisy.max(), 200)
    out = cal.transform(grid)
    assert (np.diff(out) >= -1e-12).all()
    assert um.ece(cal.transform(noisy), va.treatment.values, va.converted.values) < um.ece(noisy, va.treatment.values, va.converted.values)
    assert cal.cace(np.array([.02]), .5)[0] == pytest.approx(.04)


def test_dragonnet_forward_and_loss_on_device(cfg):
    dev = get_device()
    net = DragonNet(len(FEATURES), 32, 2, .1).to(dev)
    x = torch.randn(16, len(FEATURES), device=dev)
    l0, l1, le = net(x)
    assert l0.shape == l1.shape == le.shape == (16,) and l0.device.type == dev.type
    t = torch.randint(0, 2, (16,), device=dev).float(); y = torch.randint(0, 2, (16,), device=dev).float()
    tot, *_ = dragon_loss(net, x, t, y, 1.0, .5)
    tot.backward()
    assert torch.isfinite(tot)


def test_dragonnet_fit_predict_save_load(cfg, small_data, tmp_path):
    _, s = small_data
    m = DragonNetCUDA(cfg, FEATURES).fit(s["train"], s["val"])
    tau = m.predict_tau(s["test"])
    assert tau.shape == (len(s["test"]),) and np.isfinite(tau).all()
    assert len(m.history) >= 1 and {"train_total", "val_outcome", "val_targeted"} <= set(m.history[0])
    m.save(tmp_path)
    m2 = DragonNetCUDA.load(tmp_path / "dragonnet_cuda.pt", cfg)
    assert np.allclose(m2.predict_tau(s["test"]), tau, atol=1e-5)


def test_xgb_learners_use_cuda_and_learn(cfg, small_data, tmp_path):
    from src.models.meta_learners import XLearnerCUDA, DRLearnerCUDA, make_clf
    assert make_clf(cfg).get_params()["device"] == ("cuda" if torch.cuda.is_available() else "cpu")
    _, s = small_data
    for cls in (XLearnerCUDA, DRLearnerCUDA):
        m = cls(cfg, FEATURES).fit(s["train"])
        tau = m.predict_tau(s["test"])
        assert np.isfinite(tau).all() and tau.std() > 0
        assert np.corrcoef(tau, s["test"].tau_true)[0, 1] > 0.1
        assert all((tmp_path / p.split("\\")[-1].split("/")[-1]).parent == tmp_path for p in m.save(tmp_path))


def test_pipeline_artifacts_and_policy_report(cfg, small_data, tmp_path):
    """Train tiny models into tmp dirs, evaluate, assert all deliverables exist."""
    from src.models.trainer import train_all
    from src.evaluation import run_eval
    _, s = small_data
    reg, _ = train_all(cfg, s, tmp_path / "models")
    for f in ["model_registry.json", "calibrator.joblib", "dragonnet_cuda.pt", "x_learner_cuda.joblib",
              "dr_learner_cuda.joblib", "baseline_organic_pcvr.joblib"]:
        assert (tmp_path / "models" / f).exists(), f
    assert reg["serving_model"] in {"x_learner", "dr_learner", "dragonnet"}
    comp, rep = run_eval.run(cfg, s, tmp_path / "models", tmp_path / "metrics", tmp_path / "plots", budget=5000)
    for f in ["model_comparison.json", "decile_calibration_table.csv", "policy_simulation_report.json"]:
        assert (tmp_path / "metrics" / f).exists(), f
    for f in ["dragonnet_training_curves", "qini_uplift_curves", "decile_calibration_bar", "policy_iroas_spend_waste", "xgb_uplift_feature_importance"]:
        assert (tmp_path / "plots" / f"{f}.png").exists(), f
    assert len(pd.read_csv(tmp_path / "metrics" / "decile_calibration_table.csv")) == 10
    std, raw, qa = rep["policies"]
    assert std["total_spend"] == pytest.approx(5000, rel=1e-3)
    assert qa["total_spend"] <= 5000 * 1.01
    assert qa["pct_budget_wasted_on_sure_things"] < std["pct_budget_wasted_on_sure_things"]
    assert qa["iROAS"] > std["iROAS"]


def test_bidder_rules_vectorised():
    from src.bidding import uplift_bidder as ub
    from src.utils.config import load_config
    b = load_config()["bidding"]
    mu0 = np.array([.5, .1, .02, .1]); tau = np.array([.0, .08, .01, -.05])
    out = ub.quadrant_aware_bids(mu0, tau, np.full(4, 25.), np.full(4, 5.), 1.0, b)
    assert list(ub.QUAD_CODES[out["quadrant"]]) == ["SURE_THING", "PERSUADABLE", "LOST_CAUSE", "SLEEPING_DOG"]
    assert out["shaded_cpm"][0] == 0 and out["shaded_cpm"][2] == 0 and out["shaded_cpm"][3] == 0
    assert b["min_cpm"] <= out["shaded_cpm"][1] <= b["max_cpm"]
    assert out["shaded_cpm"][1] <= out["recommended_cpm"][1]  # shading never raises the bid


def test_pacing_controller_direction():
    from src.bidding.uplift_bidder import PacingController
    p = PacingController()
    assert p.update(spent=100, total_budget=1000, elapsed_frac=.5) > 1.0   # under-delivering -> raise
    p2 = PacingController()
    assert p2.update(spent=900, total_budget=1000, elapsed_frac=.5) < 1.0  # overspending -> lower
