"""End-to-end training: delayed-feedback IPW labels -> ESMM+DCNv2+PLE (GPU, AMP) -> CUDA XGBoost baseline ->
isotonic calibration -> censored bid shader -> evaluation, ECOA audit, OE seeding, replay benchmark and plots."""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bidding.valuation_engine import FintechBiddingEngine, simulate_auction_replay  # noqa: E402
from src.data.features import CAT_COLS, CONT_COLS, FEATURE_COLS, PROTECTED_GROUPS, encode_frame  # noqa: E402
from src.models.calibration_and_fairness import (CalibratorSet, assert_no_protected_features, ece, ecoa_report,  # noqa: E402
                                                 fit_calibrators, reliability_curve)
from src.models.censored_bid_shader import CensoredBidShader, censored_lognormal_nll, lognormal_cdf  # noqa: E402
from src.models.esmm_dcn_ple import ESMMDCNPLE, esmm_loss  # noqa: E402
from src.models.xgb_baseline import XGBFunnel  # noqa: E402
from src.utils.gpu_utils import device_info, ensure_output_tree, get_device, load_config, make_amp, out_dir, seed_everything  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger("fintech.train")


# ----------------------------------------------------------------------------- delayed feedback labels
class DelayCDF:
    """Empirical CDF of underwriting delay, estimated per outcome on fully matured applications (age >= max delay)."""

    def __init__(self, df: pd.DataFrame, max_hours: float) -> None:
        mature = df[(df["application"] == 1) & (df["observation_age_hours"] >= max_hours)]
        self.sorted = {1: np.sort(mature.loc[mature["approved_observed"] == 1, "underwriting_delay_hours"].to_numpy()),
                       0: np.sort(mature.loc[mature["approved_observed"] == 0, "underwriting_delay_hours"].to_numpy())}

    def __call__(self, y: np.ndarray, age: np.ndarray) -> np.ndarray:
        out = np.ones(len(y))
        for k in (0, 1):
            m = y == k
            if m.any() and len(self.sorted[k]):
                out[m] = np.searchsorted(self.sorted[k], age[m], side="right") / len(self.sorted[k])
        return out


@dataclass
class Labels:
    click: np.ndarray; app: np.ndarray; approve: np.ndarray; mask: np.ndarray; w: np.ndarray
    bounty: np.ndarray; bmask: np.ndarray

    def tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        d = {"click": self.click, "app": self.app, "approve": self.approve, "approve_mask": self.mask, "w": self.w,
             "bounty": self.bounty, "bounty_mask": self.bmask}
        return {k: torch.from_numpy(v.astype(np.float32)).to(device) for k, v in d.items()}


def make_labels(df: pd.DataFrame, cdf: DelayCDF, variant: str, clip: float) -> Labels:
    app = df["application"].to_numpy(float)
    obs = df["is_decision_observed"].to_numpy(bool)
    y = df["approved_observed"].to_numpy(float)
    age = df["observation_age_hours"].to_numpy()
    decided_app = (app > 0) & obs
    w = np.ones(len(df))
    if variant == "ipw":
        f = cdf(np.nan_to_num(y).astype(int), age)
        w = np.where(decided_app, 1.0 / np.clip(f, 1.0 / clip, 1.0), 1.0)
    mask = np.ones(len(df)) if variant == "pending_as_reject" else obs.astype(float)
    bounty = np.nan_to_num(df["bounty_usd_observed"].to_numpy(float))
    return Labels(df["click"].to_numpy(float), app, np.nan_to_num(y), mask, w, bounty, (bounty > 0).astype(float))


# ----------------------------------------------------------------------------- ESMM training
def train_esmm(cfg: dict, tr: tuple, lab_tr: Labels, va: tuple, lab_va: Labels, device: torch.device, epochs: int,
               tag: str) -> tuple[ESMMDCNPLE, list[dict], dict]:
    c = cfg["esmm"]
    kw = dict(emb_dim=c["emb_dim"], cross_layers=c["cross_layers"], deep_dim=c["deep_dim"], expert_dim=c["expert_dim"],
              n_shared_experts=c["n_shared_experts"], n_task_experts=c["n_task_experts"], ple_levels=c["ple_levels"],
              tower_dim=c["tower_dim"], bounty_scale=c["bounty_scale"], dropout=c["dropout"])
    model = ESMMDCNPLE(**kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=epochs * ((len(tr[0]) + c["batch_size"] - 1) // c["batch_size"]))
    autocast, scaler = make_amp(device)
    cat, cont = (torch.from_numpy(a).to(device) for a in tr)
    vcat, vcont = (torch.from_numpy(a).to(device) for a in va)
    Lt, Lv = lab_tr.tensors(device), lab_va.tensors(device)
    n, bs = len(cat), c["batch_size"]
    lossf = lambda o, b: esmm_loss(o, b, c["aux_weight"], c["bounty_weight"], c["huber_delta"], c["bounty_scale"])  # noqa: E731
    best, best_state, hist = float("inf"), None, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            with autocast():
                out = model(cat[idx], cont[idx])
            loss, _ = lossf(out, {k: v[idx] for k, v in Lt.items()})
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.inference_mode():
            vl, parts = 0.0, {}
            for i in range(0, len(vcat), 16384):
                sl = slice(i, i + 16384)
                with autocast():
                    o = model(vcat[sl], vcont[sl])
                l, p = lossf(o, {k: v[sl] for k, v in Lv.items()})
                vl += float(l) * (min(i + 16384, len(vcat)) - i)
        vl /= len(vcat)
        hist.append({"epoch": ep + 1, "train_loss": tot / n, "val_loss": vl})
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}
        log.info("[%s] epoch %02d train=%.5f val=%.5f", tag, ep + 1, tot / n, vl)
    model.load_state_dict(best_state)
    return model.eval(), hist, kw


@torch.inference_mode()
def predict_arrays(model: ESMMDCNPLE, cat: np.ndarray, cont: np.ndarray, device: torch.device, bs: int = 16384) -> dict[str, np.ndarray]:
    outs: dict[str, list] = {"p_ctr": [], "p_cvr": [], "p_approval": [], "bounty": []}
    for i in range(0, len(cat), bs):
        p = model.predict(torch.from_numpy(cat[i:i + bs]).to(device), torch.from_numpy(cont[i:i + bs]).to(device))
        for k in outs:
            outs[k].append(p[k].float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


# ----------------------------------------------------------------------------- shader training
def train_shader(cfg: dict, tr: tuple, price_tr: np.ndarray, won_tr: np.ndarray, va: tuple, price_va: np.ndarray, won_va: np.ndarray,
                 device: torch.device) -> tuple[CensoredBidShader, list[dict], dict]:
    c = cfg["shader"]
    kw = dict(emb_dim=c["emb_dim"], hidden=c["hidden"], mu0=float(np.log(price_tr).mean()))
    model = CensoredBidShader(**kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=1e-5)
    autocast, scaler = make_amp(device)
    T = lambda a, dt=torch.float32: torch.from_numpy(a).to(device=device, dtype=dt)  # noqa: E731
    cat, cont, price, won = T(tr[0], torch.int64), T(tr[1]), T(price_tr), T(won_tr)
    vcat, vcont, vprice, vwon = T(va[0], torch.int64), T(va[1]), T(price_va), T(won_va)
    n, bs = len(cat), c["batch_size"]
    best, best_state, hist = float("inf"), None, []
    for ep in range(c["epochs"]):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            with autocast():
                mu, sg = model(cat[idx], cont[idx])
            loss = censored_lognormal_nll(mu, sg, price[idx], won[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.inference_mode():
            mu, sg = model(vcat, vcont)
            vl = float(censored_lognormal_nll(mu, sg, vprice, vwon))
        hist.append({"epoch": ep + 1, "train_nll": tot / n, "val_nll": vl})
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    log.info("[shader] best val NLL %.4f", best)
    return model.eval(), hist, kw


# ----------------------------------------------------------------------------- metrics
def clf_metrics(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> dict[str, float]:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    if len(np.unique(y)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan"), "logloss": float("nan"), "ece": float("nan"), "n": int(len(y)), "n_pos": int(y.sum())}
    return {"roc_auc": float(roc_auc_score(y, p, sample_weight=w)), "pr_auc": float(average_precision_score(y, p, sample_weight=w)),
            "logloss": float(log_loss(y, p, sample_weight=w, labels=[0, 1])), "brier": float(brier_score_loss(y, p, sample_weight=w)),
            "ece": ece(y, p, 10, w), "n": int(len(y)), "n_pos": int(y.sum()), "mean_pred": float(np.average(p, weights=w)),
            "mean_true": float(np.average(y, weights=w))}


def head_eval(test: pd.DataFrame, pred: dict[str, np.ndarray]) -> dict[str, Any]:
    y_ctr, y_cvr, y_apr = test["click"].to_numpy(), test["eval_app_latent"].to_numpy(), test["eval_approval_latent"].to_numpy()
    joint = pred["p_ctr"] * pred["p_cvr"] * pred["p_approval"]
    ap = test["truth_approved"].to_numpy() > 0
    return {"ctr": clf_metrics(y_ctr, pred["p_ctr"]), "cvr": clf_metrics(y_cvr, pred["p_cvr"]),
            "approval": clf_metrics(y_apr, pred["p_approval"]), "approved_per_impression": clf_metrics(test["truth_approved"].to_numpy(), joint),
            "bounty_mae_usd_on_approved": float(np.abs(pred["bounty"][ap] - test["truth_bounty_usd"].to_numpy()[ap]).mean()) if ap.any() else float("nan"),
            "expected_bounty_mae_usd_all": float(np.abs(pred["bounty"] - test["truth_exp_bounty"].to_numpy()).mean()),
            "prob_rmse_vs_truth": {"ctr": float(np.sqrt(np.mean((pred["p_ctr"] - test["truth_p_ctr"]) ** 2))),
                                    "cvr": float(np.sqrt(np.mean((pred["p_cvr"] - test["truth_p_cvr"]) ** 2))),
                                    "approval": float(np.sqrt(np.mean((pred["p_approval"] - test["truth_p_approval"]) ** 2)))}}


def approval_ablation_row(test: pd.DataFrame, p_appr: np.ndarray) -> dict[str, float]:
    m = clf_metrics(test["eval_approval_latent"].to_numpy(), p_appr)
    wgt = (test["truth_p_ctr"] * test["truth_p_cvr"]).to_numpy()          # funnel-weighted bias: who actually applies
    bias = float((np.average(p_appr, weights=wgt) - np.average(test["truth_p_approval"], weights=wgt)) / np.average(test["truth_p_approval"], weights=wgt))
    return {"roc_auc": m["roc_auc"], "logloss": m["logloss"], "ece": m["ece"], "funnel_weighted_bias_pct": 100 * bias,
            "rmse_vs_truth": float(np.sqrt(np.mean((p_appr - test["truth_p_approval"]) ** 2)))}


# ----------------------------------------------------------------------------- main
def main(skip_plots: bool = False) -> dict[str, Any]:
    t_start = time.time()
    cfg = load_config()
    seed_everything(cfg["seed"])
    ensure_output_tree()
    device = get_device()
    log.info("device: %s", device_info())
    od, md, mt = out_dir("data"), out_dir("models"), out_dir("metrics")
    df = pd.read_parquet(od / "bid_requests.parquet")
    audit = pd.read_parquet(od / "audit_shadow_attributes.parquet")
    dc = cfg["data"]
    tr_df = df[df["event_day"] < dc["train_end_day"]].reset_index(drop=True)
    va_df = df[(df["event_day"] >= dc["train_end_day"]) & (df["event_day"] < dc["val_end_day"])].reset_index(drop=True)
    te_df = df[df["event_day"] >= dc["val_end_day"]].reset_index(drop=True)
    log.info("split train/val/test = %d/%d/%d", len(tr_df), len(va_df), len(te_df))
    enc = {k: encode_frame(d) for k, d in (("tr", tr_df), ("va", va_df), ("te", te_df))}
    assert not any(c in tr_df.columns[tr_df.columns.str.startswith("shadow")] for c in FEATURE_COLS)

    cdf = DelayCDF(tr_df, dc["max_underwriting_hours"])
    clip = cfg["esmm"]["ipw_clip"]
    lab = {v: {k: make_labels(d, cdf, v, clip) for k, d in (("tr", tr_df), ("va", va_df))} for v in ("ipw", "pending_as_reject", "drop_pending")}
    apps = tr_df[tr_df["application"] == 1]
    pending_share = float((apps["is_decision_observed"] == 0).mean())
    log.info("train applications=%d, pending decisions=%.1f%%", len(apps), 100 * pending_share)

    # ---------------- ESMM (main = IPW delayed-feedback weighting)
    esmm, hist, esmm_kw = train_esmm(cfg, enc["tr"], lab["ipw"]["tr"], enc["va"], lab["ipw"]["va"], device, cfg["esmm"]["epochs"], "esmm-ipw")
    raw = {k: predict_arrays(esmm, *enc[k], device) for k in enc}

    # ---------------- calibration (isotonic on validation fold, observed labels)
    v = va_df
    vl = lab["ipw"]["va"]
    clicked = v["click"].to_numpy() > 0
    decided = (v["application"].to_numpy() > 0) & (v["is_decision_observed"].to_numpy() > 0)
    cal, cal_report = fit_calibrators({
        "ctr": (raw["va"]["p_ctr"], v["click"].to_numpy(float), np.ones(len(v))),
        "cvr": (raw["va"]["p_cvr"][clicked], v["application"].to_numpy(float)[clicked], np.ones(clicked.sum())),
        "approval": (raw["va"]["p_approval"][decided], vl.approve[decided], vl.w[decided])}, cfg["seed"])
    cal.save(md / "calibrators.joblib")
    cal_pred = {"p_ctr": cal.apply_np("ctr", raw["te"]["p_ctr"]), "p_cvr": cal.apply_np("cvr", raw["te"]["p_cvr"]),
                "p_approval": cal.apply_np("approval", raw["te"]["p_approval"]), "bounty": raw["te"]["bounty"]}
    log.info("calibration: %s", {h: r["choice"] for h, r in cal_report.items()})

    # ---------------- CUDA XGBoost baseline
    L = lab["ipw"]["tr"]
    xgbm = XGBFunnel(cfg["xgb"], "cuda" if device.type == "cuda" else "cpu", cfg["seed"]).fit(
        *enc["tr"], L.click, L.app, L.approve, L.mask, L.w, L.bounty, L.bmask)
    xgbm.save(md)
    xgb_pred = xgbm.predict(*enc["te"])

    esmm_raw_eval, esmm_cal_eval, xgb_eval = head_eval(te_df, raw["te"]), head_eval(te_df, cal_pred), head_eval(te_df, xgb_pred)

    # ---------------- delayed-feedback ablation
    abl: dict[str, Any] = {"train_pending_share_of_applications": pending_share, "variants": {}}
    abl["variants"]["ipw_weighted (ours)"] = approval_ablation_row(te_df, raw["te"]["p_approval"])
    for variant, label in (("pending_as_reject", "pending treated as rejection"), ("drop_pending", "drop pending, no reweighting")):
        m, _, _ = train_esmm(cfg, enc["tr"], lab[variant]["tr"], enc["va"], lab[variant]["va"], device, cfg["esmm"]["ablation_epochs"], f"esmm-{variant}")
        abl["variants"][label] = approval_ablation_row(te_df, predict_arrays(m, *enc["te"], device)["p_approval"])
        del m

    # ---------------- censored shader
    won_tr, won_va = tr_df["won"].to_numpy(np.float32), va_df["won"].to_numpy(np.float32)
    price = lambda d: np.where(d["won"] > 0, d["clearing_price_cpm_observed"], d["logged_bid_cpm"]).astype(np.float32)  # noqa: E731
    shader, shist, shader_kw = train_shader(cfg, enc["tr"], price(tr_df), won_tr, enc["va"], price(va_df), won_va, device)
    with torch.inference_mode():
        tcat, tcont = (torch.from_numpy(a).to(device) for a in enc["te"])
        mu, sg = shader(tcat, tcont)
        tpr = torch.from_numpy(price(te_df)).to(device)
        twon = torch.from_numpy(te_df["won"].to_numpy(np.float32)).to(device)
        te_nll = float(censored_lognormal_nll(mu, sg, tpr, twon))
        pw = lognormal_cdf(torch.from_numpy(te_df["logged_bid_cpm"].to_numpy(np.float32)).to(device), mu, sg).cpu().numpy()
        # naive baseline: single global log-normal fitted by censored MLE-free moment match on observed wins
        base_mu = torch.full_like(mu, float(np.log(price(tr_df)).mean())); base_sg = torch.full_like(sg, float(np.log(price(tr_df)).std()))
        base_nll = float(censored_lognormal_nll(base_mu, base_sg, tpr, twon))
    shader_eval = {"test_nll": te_nll, "global_lognormal_nll": base_nll, "winrate_pred": float(pw.mean()),
                   "winrate_obs": float(te_df["won"].mean()), "win_prob_ece": ece(te_df["won"].to_numpy(float), pw),
                   "win_prob_auc": float(roc_auc_score(te_df["won"], pw)),
                   "mu_mae_vs_truth": float(np.abs(mu.cpu().numpy() - te_df["truth_mu"].to_numpy()).mean()),
                   "sigma_mae_vs_truth": float(np.abs(sg.cpu().numpy() - te_df["truth_sigma"].to_numpy()).mean())}

    # ---------------- persist
    torch.save(esmm.state_dict(), md / "esmm_dcn_ple.pt")
    torch.save(shader.state_dict(), md / "censored_bid_shader.pt")
    (md / "model_meta.json").write_text(json.dumps({"esmm_kwargs": esmm_kw, "shader_kwargs": shader_kw, "cat_cols": CAT_COLS, "cont_cols": CONT_COLS,
                                                    "feature_cols": FEATURE_COLS, "calibration": cal_report, "trained_on": str(device)}, indent=2))

    # ---------------- engine-level artefacts: OE seeding, ECOA audit, replay
    engine = FintechBiddingEngine.from_artifacts(cfg)
    warm = engine.warmup()
    log.info("warm single-request latency %.2f ms (%s) timings=%s", warm, engine.fast_device, engine.warmup_timings_ms)
    oe = build_oe(cfg, engine, df, cdf, clip)
    (mt / "publisher_oe.json").write_text(json.dumps(oe, indent=2))
    for r in oe["seed_events"]:
        engine.breaker.record(r["publisher"], r["ssp"], r["expected"], r["observed"], r["n"])
    ecoa = run_ecoa(cfg, engine, te_df, audit, enc["te"])
    (mt / "ecoa_audit.json").write_text(json.dumps(ecoa, indent=2))
    replay = simulate_auction_replay(engine, te_df, n=30000, seed=7)
    (mt / "auction_replay_default.json").write_text(json.dumps(replay, indent=2, default=float))
    log.info("replay: naive eCAC=%s aware eCAC=%s", replay["naive_cpa"]["ecac_usd"], replay["approval_aware"]["ecac_usd"])

    curves = {}
    for name, p, y_key in (("ctr", "p_ctr", "click"), ("cvr", "p_cvr", "eval_app_latent"), ("approval", "p_approval", "eval_approval_latent")):
        y = te_df[y_key].to_numpy(float)
        curves[name] = {"esmm_raw": reliability_curve(y, raw["te"][p]), "esmm_calibrated": reliability_curve(y, cal_pred[p]),
                        "xgb": reliability_curve(y, xgb_pred[p])}
    report = {"device": device_info(), "splits": {"train": len(tr_df), "val": len(va_df), "test": len(te_df)},
              "esmm_raw": esmm_raw_eval, "esmm_calibrated": esmm_cal_eval, "xgboost_cuda": xgb_eval, "calibration": cal_report,
              "reliability_curves": curves, "delayed_feedback_ablation": abl, "bid_shader": shader_eval,
              "esmm_history": hist, "shader_history": shist, "warm_latency_ms": warm,
              "latency_device_timings_ms": engine.warmup_timings_ms, "train_seconds": time.time() - t_start}
    (mt / "model_metrics.json").write_text(json.dumps(report, indent=2, default=float))
    flat = [{"model": m, "head": h, **{k: v for k, v in e[h].items() if k in ("roc_auc", "pr_auc", "logloss", "ece")}}
            for m, e in (("ESMM (raw)", esmm_raw_eval), ("ESMM (calibrated)", esmm_cal_eval), ("XGBoost CUDA", xgb_eval))
            for h in ("ctr", "cvr", "approval", "approved_per_impression")]
    pd.DataFrame(flat).round(5).to_csv(mt / "model_comparison.csv", index=False)

    if not skip_plots:
        from src.training.plots import make_all_plots
        make_all_plots(report, replay, oe, ecoa, te_df, engine)
    log.info("pipeline finished in %.1fs", time.time() - t_start)
    return report


def build_oe(cfg: dict, engine: FintechBiddingEngine, d: pd.DataFrame, cdf: DelayCDF, clip: float) -> dict[str, Any]:
    """Observed-vs-Expected approval ratios on decided applications (IPW-corrected for pending decisions)."""
    a = d[(d["application"] == 1) & (d["is_decision_observed"] == 1)].reset_index(drop=True)
    cat, cont = encode_frame(a)
    p = engine.score(cat, cont)["p_approval"].float().cpu().numpy()
    y = a["approved_observed"].to_numpy(float)
    f = cdf(y.astype(int), a["observation_age_hours"].to_numpy())
    w = 1.0 / np.clip(f, 1.0 / clip, 1.0)
    rows, events = [], []
    for dim, col in (("publisher", "publisher_category"), ("ssp", "ssp_id")):
        for k, g in a.groupby(col):
            idx = g.index.to_numpy()
            e, o = float((w[idx] * p[idx]).sum()), float((w[idx] * y[idx]).sum())
            rows.append({"dimension": dim, "key": k, "applications": int(len(idx)), "expected": e, "observed": o, "oe_ratio": o / e if e else None})
    pubs, ssps = a["publisher_category"].to_numpy(), a["ssp_id"].to_numpy()
    for (pb, sp), g in a.groupby(["publisher_category", "ssp_id"]):
        idx = g.index.to_numpy()
        events.append({"publisher": pb, "ssp": sp, "n": int(len(idx)), "expected": float((w[idx] * p[idx]).sum() * len(idx) / w[idx].sum()),
                       "observed": float((w[idx] * y[idx]).sum() * len(idx) / w[idx].sum())})
    return {"table": rows, "seed_events": events}


def run_ecoa(cfg: dict, engine: FintechBiddingEngine, te: pd.DataFrame, audit: pd.DataFrame, enc_te: tuple) -> dict[str, Any]:
    air_t = cfg["ecoa"]["air_threshold"]
    s = engine.score(*enc_te)
    d = engine.decide(s, 0.0)
    sel = (d["code"] == 0)
    groups = te[["request_id"]].merge(audit, on="request_id", how="left")["shadow_protected_group"].to_numpy()
    fc = assert_no_protected_features(FEATURE_COLS, tensor_width=enc_te[0].shape[1] + enc_te[1].shape[1], expected_width=len(CAT_COLS) + len(CONT_COLS))
    rep = ecoa_report(sel, s["ev_cpm"].float().cpu().numpy(), groups, fc, air_t)
    strat = {}
    from src.models.calibration_and_fairness import adverse_impact_ratio
    for p in te["publisher_category"].unique():
        m = (te["publisher_category"] == p).to_numpy()
        if sel[m].sum() >= 20:
            strat[p] = adverse_impact_ratio(sel[m].astype(float), groups[m])["min_air"]
    rep["min_air_within_publisher"] = strat
    rep["decision_rule"] = "selection = final decision is BID at lambda=0 (no circuit breaker) on held-out test traffic"
    rep["cohorts"] = PROTECTED_GROUPS
    return rep


if __name__ == "__main__":
    main()
