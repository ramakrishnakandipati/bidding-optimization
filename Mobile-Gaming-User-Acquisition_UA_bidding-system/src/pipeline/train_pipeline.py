"""End-to-end training: data -> teacher distillation -> DCNv2/PLE student -> censored shader -> calibration -> evaluation."""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ..data.features import FeatureEncoder, assign_split
from ..data.synthetic_generator import generate, load_dataset
from ..evaluation import metrics as M
from ..evaluation.visualizer import render_all
from ..models.bid_shader import censored_lognormal_nll, lognormal_cdf
from ..models.calibration import IsotonicCalibrator, PlattCalibrator, PowerCalibrator, expected_calibration_error
from ..models.losses import esmm_loss, zilln_nll
from ..models.multitask_net import UAMultiTaskNet
from ..models.teacher_distill import fit_and_distill
from ..utils.device import (amp_ctx, ensure_output_tree, get_device, gpu_info, latency_percentiles, load_config, log_gpu_telemetry,
                            out_dir, save_json, seed_everything)
from ..utils.logger import get_logger, log_event
from .inference import UAEngine, build_shader, build_student

log = get_logger("ua.train")


# ----------------------------------------------------------------------------- tensors
def make_tensors(df: pd.DataFrame, enc: FeatureEncoder, device, pseudo: pd.DataFrame | None, pseudo_w: float) -> dict:
    cat, cont = enc.transform(df)
    inst = df["installed"].to_numpy() == 1
    mature = df["d30_matured"].to_numpy() == 1
    y = np.stack([df["iap_d7"], df["iap_d30"], df["iaa_d7"], df["iaa_d30"]], 1).astype(np.float32)
    w = np.where(inst & mature, 1.0, 0.0).astype(np.float32)
    if pseudo is not None:
        ps = pseudo.set_index("imp_id")
        imm = inst & ~mature
        ids = df["imp_id"].to_numpy()[imm]
        y[imm, 0], y[imm, 1] = ps.loc[ids, "pseudo_iap_d7"].to_numpy(), ps.loc[ids, "pseudo_iap_d30"].to_numpy()
        y[imm, 2], y[imm, 3] = ps.loc[ids, "pseudo_iaa_d7"].to_numpy(), ps.loc[ids, "pseudo_iaa_d30"].to_numpy()
        w[imm] = pseudo_w
    t = lambda a, dt=None: torch.as_tensor(a, device=device, dtype=dt)
    return {"cat": t(cat), "cont": t(cont), "clicked": t(df["clicked"].to_numpy(), torch.float32), "installed": t(df["installed"].to_numpy(), torch.float32),
            "y": t(y), "w": t(w), "mkt": t(df["market_clearing_ecpm"].to_numpy(), torch.float32), "won": t(df["won"].to_numpy(), torch.float32)}


def ltv_loss(o: torch.Tensor, y: torch.Tensor, w: torch.Tensor, s: dict) -> tuple[torch.Tensor, torch.Tensor]:
    m = w > 0
    if not bool(m.any()):
        z = o.sum() * 0.0
        return z, z
    o, y, w = o[m].float(), y[m], w[m]
    nll = zilln_nll(o[:, 0], o[:, 1], o[:, 2], y[:, 0], w) + zilln_nll(o[:, 3], o[:, 4], o[:, 5], y[:, 1], w)
    iaa = (F.smooth_l1_loss(F.softplus(o[:, 6]) * 5, y[:, 2] * 5, reduction="none") + F.smooth_l1_loss(F.softplus(o[:, 7]) * 5, y[:, 3] * 5, reduction="none"))
    return s["w_zilln"] * nll, s["w_iaa"] * (iaa * w).sum() / w.sum()


_COMPILE_OK: bool | None = None   # cache the first outcome so the fallback warning is logged once


def maybe_compile(model, sample, device, mode: str):
    global _COMPILE_OK
    if mode not in ("auto", True, "true") or device.type != "cuda" or _COMPILE_OK is False:
        return model, False
    try:
        cm = torch.compile(model)
        out = cm(*sample)
        (out["z_ctr"].sum() + out["ltv"].sum()).backward()
        model.zero_grad(set_to_none=True)
        _COMPILE_OK = True
        return cm, True
    except Exception as e:   # Triton / MSVC missing on Windows etc.
        _COMPILE_OK = False
        log.warning("torch.compile unavailable (%s: %s) -> eager mode", type(e).__name__, str(e).splitlines()[0][:120])
        model.zero_grad(set_to_none=True)
        torch._dynamo.reset()
        return model, False


def train_student(cfg: dict, enc: FeatureEncoder, tr: dict, va: dict, device, tag: str) -> tuple[UAMultiTaskNet, dict]:
    s = cfg["student"]
    amp = bool(cfg["cuda"].get("amp", True)) and device.type == "cuda"
    model = build_student(cfg, enc.cardinalities)
    model.id_dropout = s["id_dropout"]
    model.to(device)
    run, compiled = maybe_compile(model, (tr["cat"][:256], tr["cont"][:256]), device, cfg["cuda"].get("compile", "auto"))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
    n, bs = tr["cat"].shape[0], s["batch_size"]
    steps = s["epochs"] * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=s["lr"], total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(s.get("ema_decay", 0.97)))   # EMA weights stabilise the heavy-tailed LTV head
    hist, best, best_state = [], 1e9, None
    t0 = time.time()
    for ep in range(s["epochs"]):
        model.train()
        perm = torch.randperm(n, device=device)
        tot = {"loss": 0.0, "esmm": 0.0, "zilln": 0.0, "iaa": 0.0}
        nb = 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            with amp_ctx(device, amp):
                out = run(tr["cat"][idx], tr["cont"][idx])
            l_esmm, _ = esmm_loss(out["z_ctr"], out["z_cti"], tr["clicked"][idx], tr["installed"][idx], s["w_ctr"], s["w_ipm"])
            l_z, l_i = ltv_loss(out["ltv"], tr["y"][idx], tr["w"][idx], s)
            loss = l_esmm + l_z + l_i
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update_parameters(model)
            for k, v in (("loss", loss), ("esmm", l_esmm), ("zilln", l_z), ("iaa", l_i)):
                tot[k] += float(v.detach())
            nb += 1
        model.eval()
        ema.module.eval()
        with torch.no_grad(), amp_ctx(device, amp):
            vo = ema.module(va["cat"], va["cont"])
        v_esmm, _ = esmm_loss(vo["z_ctr"], vo["z_cti"], va["clicked"], va["installed"], s["w_ctr"], s["w_ipm"])
        v_z, v_i = ltv_loss(vo["ltv"], va["y"], va["w"], s)
        val = float(v_esmm + v_z + v_i)
        rec = {"epoch": ep + 1, **{f"train_{k}": v / nb for k, v in tot.items()}, "val_esmm": float(v_esmm), "val_zilln": float(v_z), "val_iaa": float(v_i),
               "val_total": val, "elapsed_s": round(time.time() - t0, 1), "vram_mb": gpu_info().get("allocated_mb")}
        hist.append(rec)
        if val < best:
            best, best_state = val, {k: v.detach().clone() for k, v in ema.module.state_dict().items()}
        if (ep + 1) % 3 == 0 or ep == 0:
            log.info("[%s] ep %02d train=%.4f val=%.4f (esmm %.4f zilln %.4f)", tag, ep + 1, rec["train_loss"], val, rec["val_esmm"], rec["val_zilln"])
    model.load_state_dict(best_state)
    model.eval()
    meta = {"tag": tag, "compiled": compiled, "amp": amp, "best_val": best, "epochs": s["epochs"], "train_seconds": round(time.time() - t0, 1),
            "best_epoch": int(np.argmin([h["val_total"] for h in hist]) + 1), "n_train": n}
    return model, {"history": hist, "meta": meta}


@torch.no_grad()
def predict_student(model, cat, cont, device, amp=True) -> dict[str, np.ndarray]:
    outs = []
    for i in range(0, cat.shape[0], 32768):
        with amp_ctx(device, amp):
            o = model(cat[i:i + 32768], cont[i:i + 32768])
        outs.append({k: v.cpu().numpy() for k, v in UAMultiTaskNet.decode(o).items()})
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def train_shader(cfg: dict, enc, tr: dict, va: dict, device):
    sc = cfg["shader"]
    amp = bool(cfg["cuda"].get("amp", True)) and device.type == "cuda"
    net = build_shader(cfg, enc.cardinalities).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=sc["lr"], weight_decay=1e-5)
    n, bs = tr["cat"].shape[0], sc["batch_size"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=sc["lr"], total_steps=sc["epochs"] * ((n + bs - 1) // bs))
    hist, best, best_state = [], 1e9, None
    for ep in range(sc["epochs"]):
        net.train()
        perm = torch.randperm(n, device=device)
        tl, nb = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            with amp_ctx(device, amp):
                mu, sg = net(tr["cat"][idx], tr["cont"][idx])
            loss = censored_lognormal_nll(mu.float(), sg.float(), tr["mkt"][idx], tr["won"][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step(); sched.step()
            tl += float(loss.detach()); nb += 1
        net.eval()
        with torch.no_grad(), amp_ctx(device, amp):
            mu, sg = net(va["cat"], va["cont"])
        vl = float(censored_lognormal_nll(mu.float(), sg.float(), va["mkt"], va["won"]))
        hist.append({"epoch": ep + 1, "train_nll": tl / nb, "val_nll": vl})
        if vl < best:
            best, best_state = vl, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    log.info("[shader] best val censored NLL %.4f", best)
    return net, hist


def lgb_baselines(enc, d_tr, d_te, df_tr, df_te, cfg) -> dict:
    """LightGBM tabular baselines on impression-time features only (same inputs as the student)."""
    def feats(d):
        return np.concatenate([d["cat"].cpu().numpy(), d["cont"].cpu().numpy()], 1)
    Xtr, Xte = feats(d_tr), feats(d_te)
    cat_idx = list(range(9))
    res = {}
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.85, colsample_bytree=0.85, random_state=cfg["seed"], verbose=-1)
    m.fit(Xtr, df_tr["installed"], categorical_feature=cat_idx[2:])
    p = m.predict_proba(Xte)[:, 1]
    res["lightgbm_pipm"] = {"auc": M.auc(df_te["installed"], p), "logloss": M.logloss(df_te["installed"], p)}
    itr, ite = df_tr["installed"].to_numpy() == 1, df_te["installed"].to_numpy() == 1
    r = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.85, colsample_bytree=0.85, random_state=cfg["seed"], verbose=-1)
    r.fit(Xtr[itr], df_tr["ltv_d30"][itr], categorical_feature=cat_idx[2:])
    pr = r.predict(Xte[ite])
    res["lightgbm_ltv30"] = {"gini": M.gini(df_te["ltv_d30"][ite], pr), "wape": M.wape(df_te["ltv_d30"][ite], pr)}
    return res


def ltv_eval(pred: dict, df: pd.DataFrame, mask: np.ndarray, tag: str) -> dict:
    y30, y7 = df["ltv_d30"].to_numpy()[mask], df["ltv_d7"].to_numpy()[mask]
    p30, p7 = pred["pltv30"][mask], pred["pltv7"][mask]
    iap30 = df["iap_d30"].to_numpy()[mask]
    whale = (y30 >= 100).astype(int)
    dl = M.decile_lift(y30, p30)
    rng = np.random.default_rng(0)
    bs = [M.gini(y30[i], p30[i]) for i in (rng.integers(0, len(y30), len(y30)) for _ in range(200))] if len(y30) > 50 else []
    return {"tag": tag, "gini_d30_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None, "n_installers": int(mask.sum()), "gini_d30": M.gini(y30, p30), "gini_d7": M.gini(y7, p7),
            "wape_d30": M.wape(y30, p30), "wape_d7": M.wape(y7, p7), "r2_d30": M.r2(y30, p30),
            "bias_ratio_d30": float(p30.sum() / max(y30.sum(), 1e-9)),
            "zilln_nll_d30": M.zilln_nll_np(pred["p_pay30"][mask], pred["mu30"][mask], pred["sigma30"][mask], iap30),
            "payer_auc": M.auc((iap30 > 0).astype(int), pred["p_pay30"][mask]),
            "whale_auc": M.auc(whale, pred["whale_score"][mask]), "top_decile_lift": dl[0]["lift"],
            "top_decile_revenue_share": dl[0]["share_of_revenue"], "top3_decile_revenue_share": dl[2]["cum_share"], "decile_lift": dl}


def build_flow_examples(test_df: pd.DataFrame, teacher, vcal: dict, mature_t, recent_t) -> dict:
    """Two concrete installers per case for the end-to-end flow tab: raw record -> telemetry -> teacher -> student."""
    from ..data.features import TELEMETRY_COLS
    imp_cols = ["publisher_bundle_id", "creative_id", "device_tier", "publisher_genre", "ad_format", "os", "skan_privacy_flag", "connection_type",
                "country_tier", "hour_of_day", "floor_price_ecpm"]
    pl30 = vcal["pltv30"].cpu().numpy()
    pipm = vcal["pipm"].cpu().numpy()

    def pick(mask, kind, k=2):
        d = test_df[mask]
        if kind == "whale":
            d = d[d.ltv_d30 >= 100].sort_values("ltv_d30")
        elif kind == "payer":
            d = d[(d.iap_d30 > 0) & (d.ltv_d30 < 100)].sort_values("ltv_d30")
        else:
            d = d[d.iap_d30 == 0].sort_values("ltv_d30")
        return d.iloc[np.linspace(len(d) // 3, 2 * len(d) // 3, k).astype(int)] if len(d) >= k else d

    def pack(row, group):
        i = int(np.where(test_df.imp_id.values == row.imp_id)[0][0])
        tp = teacher.predict(test_df.iloc[[i]], 30)
        return {"group": group, "imp_id": int(row.imp_id), "impression": {c: (row[c].item() if hasattr(row[c], "item") else row[c]) for c in imp_cols},
                "auction": {"logged_bid_ecpm": float(row.logged_bid_ecpm), "won": int(row.won), "observed_clearing_ecpm": float(row.market_clearing_ecpm),
                            "true_clearing_ecpm": float(row.gt_clearing_ecpm)},
                "outcome": {"clicked": int(row.clicked), "installed": int(row.installed), "d30_matured": int(row.d30_matured), "ltv_d7": float(row.ltv_d7), "ltv_d30": float(row.ltv_d30),
                            "attribution": row.attribution},
                "telemetry": {c: float(row[c]) for c in TELEMETRY_COLS},
                "teacher": {"pred_ltv_d30": float(tp["total"][0]), "p_pay": float(tp["p_pay"][0]), "pseudo_iap_d30": float(tp["y_iap"][0]), "pseudo_iaa_d30": float(tp["iaa"][0])},
                "student": {"pIPM_calibrated": float(pipm[i]), "pLTV_D30_calibrated": float(pl30[i])}}

    ex = {"mature": [], "recent": []}
    for kind in ("whale", "nonpayer"):
        for _, r in pick(mature_t, kind).head(2).iterrows():
            ex["mature"].append(pack(r, f"mature {kind}"))
    for kind in ("whale", "nonpayer"):
        for _, r in pick(recent_t, kind).head(2).iterrows():
            ex["recent"].append(pack(r, f"recent {kind}"))
    return ex


def run(cfg: dict | None = None) -> dict:
    t_all = time.time()
    cfg = cfg or load_config()
    ensure_output_tree()
    seed_everything(cfg["seed"])
    device = get_device(cfg)
    log_event(log, "pipeline start", **gpu_info())
    # ---------------------------------------------------------------- 1. data
    if not (out_dir("data") / "impressions.parquet").exists():
        generate(cfg)
    df = load_dataset()
    split = assign_split(len(df), cfg["data"]["val_frac"], cfg["data"]["test_frac"], cfg["seed"])
    df["split"] = split
    train_df, val_df, test_df = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    enc = FeatureEncoder().fit(train_df)
    save_json(enc.to_dict(), out_dir("models") / "encoder.json")
    # ---------------------------------------------------------------- 2. teacher
    teacher, tmet, pseudo = fit_and_distill(df, split, cfg)
    log_gpu_telemetry("after_teacher")
    # ---------------------------------------------------------------- 3. student (distilled) + ablation
    pw = cfg["teacher"]["pseudo_weight"]
    tr, va, te = (make_tensors(d, enc, device, pseudo, pw) for d in (train_df, val_df, test_df))
    model, tinfo = train_student(cfg, enc, tr, va, device, "student+distill")
    log_gpu_telemetry("after_student")
    amp = tinfo["meta"]["amp"]
    ablation = None
    abl_runs: dict = {"distill": [], "no_distill": []}
    if cfg["student"].get("ablation_no_distill", True):
        def rank_eval(m):
            p = predict_student(m, te["cat"], te["cont"], device, amp)
            inst_ = test_df["installed"].to_numpy() == 1
            rec_ = inst_ & (test_df["d30_matured"].to_numpy() == 0)
            y_ = test_df["ltv_d30"].to_numpy()
            return {"gini_recent": M.gini(y_[rec_], p["pltv30"][rec_]), "whale_auc_recent": M.auc((y_[rec_] >= 100).astype(int), p["whale_score"][rec_]),
                    "gini_all": M.gini(y_[inst_], p["pltv30"][inst_]), "pipm_auc": M.auc(test_df["installed"].to_numpy(), p["pipm"])}
        tr0, va0 = make_tensors(train_df, enc, device, None, pw), make_tensors(val_df, enc, device, None, pw)
        abl_runs["distill"].append(rank_eval(model))
        model0, tinfo0 = train_student(cfg, enc, tr0, va0, device, "student-no-distill")
        ablation = (model0, tinfo0)
        abl_runs["no_distill"].append(rank_eval(model0))
        for sd in range(1, int(cfg["student"].get("ablation_seeds", 3))):
            seed_everything(cfg["seed"] + sd)
            m1, _ = train_student(cfg, enc, tr, va, device, f"student+distill[s{sd}]")
            abl_runs["distill"].append(rank_eval(m1))
            m2, _ = train_student(cfg, enc, tr0, va0, device, f"student-no-distill[s{sd}]")
            abl_runs["no_distill"].append(rank_eval(m2))
    torch.save({"state_dict": model.state_dict(), "cfg": cfg["student"], "cardinalities": enc.cardinalities, "meta": tinfo["meta"]},
               out_dir("models") / "student_dcnv2_ple.pt")
    # ---------------------------------------------------------------- 4. shader
    shader, shist = train_shader(cfg, enc, tr, va, device)
    torch.save({"state_dict": shader.state_dict(), "cardinalities": enc.cardinalities}, out_dir("models") / "bid_shader.pt")
    # ---------------------------------------------------------------- 5. calibration (validation split)
    pv = predict_student(model, va["cat"], va["cont"], device, amp)
    cal_pipm = IsotonicCalibrator().fit(pv["pipm"], val_df["installed"].to_numpy())
    vm = (val_df["installed"].to_numpy() == 1) & (val_df["d30_matured"].to_numpy() == 1)
    cal_pay = PlattCalibrator().fit(pv["p_pay30"][vm], (val_df["iap_d30"].to_numpy()[vm] > 0).astype(int), min_pos=10)
    # pLTV smooth power calibration: matured val installers use true D30, immature use teacher pseudo-labels (what is observable in production)
    vi = val_df["installed"].to_numpy() == 1
    ps_total = pseudo.set_index("imp_id")["pseudo_total_d30"]
    y_obs = np.where(val_df["d30_matured"].to_numpy() == 1, val_df["ltv_d30"].to_numpy(), val_df["imp_id"].map(ps_total).fillna(0).to_numpy())
    pay_c = cal_pay.to(device)(torch.as_tensor(pv["p_pay30"], device=device)).cpu().numpy()
    raw_ltv = pay_c * pv["cond_mean30"] + pv["iaa30"]
    cal_ltv = PowerCalibrator().fit(raw_ltv[vi], y_obs[vi])
    log.info("pLTV power calibration y=%.3f*x^%.3f, val installers=%d, raw/obs ratio=%.3f", cal_ltv.a, cal_ltv.b, int(vi.sum()), raw_ltv[vi].sum() / max(y_obs[vi].sum(), 1e-9))
    save_json({"pipm": cal_pipm.to_dict(), "pay30": cal_pay.to_dict(), "ltv30": cal_ltv.to_dict()}, out_dir("models") / "calibrators.json")
    inst_m = (train_df.installed == 1) & (train_df.d30_matured == 1)
    meta = {"model_version": "ua-dcnv2-ple-zilln-1.0", "shader_version": "censored-lognormal-1.0", "n_params": int(sum(p.numel() for p in model.parameters())),
            "mean_ltv30_installers": float(train_df.loc[inst_m, "ltv_d30"].mean()), "student": tinfo["meta"], "calibration": {"pipm": cal_pipm.fitted, "pay30": cal_pay.fitted, "ltv30": cal_ltv.fitted},
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    save_json(meta, out_dir("models") / "model_meta.json")
    test_df.to_parquet(out_dir("data") / "test_eval.parquet", index=False)
    engine = UAEngine(cfg, device)           # serving engine (calibrated) used for evaluation, simulation and latency
    # ---------------------------------------------------------------- 6. evaluation (test split, ground truth)
    pt = predict_student(model, te["cat"], te["cont"], device, amp)
    y_clk, y_ins = test_df["clicked"].to_numpy(), test_df["installed"].to_numpy()
    cal_t = cal_pipm.to(device)(torch.as_tensor(pt["pipm"], device=device)).cpu().numpy()
    ev: dict = {"ctr": {"auc": M.auc(y_clk, pt["pctr"]), "pr_auc": M.pr_auc(y_clk, pt["pctr"]), "logloss": M.logloss(y_clk, pt["pctr"]),
                        "ne": M.normalized_entropy(y_clk, pt["pctr"])},
                "pipm_raw": {"auc": M.auc(y_ins, pt["pipm"]), "pr_auc": M.pr_auc(y_ins, pt["pipm"]), "logloss": M.logloss(y_ins, pt["pipm"]),
                             "ne": M.normalized_entropy(y_ins, pt["pipm"]), "ece": expected_calibration_error(pt["pipm"], y_ins)},
                "pipm_calibrated": {"auc": M.auc(y_ins, cal_t), "pr_auc": M.pr_auc(y_ins, cal_t), "logloss": M.logloss(y_ins, cal_t),
                                    "ne": M.normalized_entropy(y_ins, cal_t), "ece": expected_calibration_error(cal_t, y_ins)},
                "oracle_pipm_auc": M.auc(y_ins, test_df["gt_pctr"] * test_df["gt_pcti"])}
    inst_t = y_ins == 1
    recent_t = inst_t & (test_df["d30_matured"].to_numpy() == 0)
    mature_t = inst_t & (test_df["d30_matured"].to_numpy() == 1)
    vcal = engine.valuate_df(test_df, apply_live=False)        # calibrated serving outputs
    pt_cal = dict(pt)
    pt_cal["pltv30"], pt_cal["pltv7"] = vcal["pltv30"].cpu().numpy(), vcal["pltv7"].cpu().numpy()
    pt_cal["p_pay30"], pt_cal["whale_score"] = vcal["p_pay"].cpu().numpy(), vcal["whale_score"].cpu().numpy()
    ev["ltv_all"] = ltv_eval(pt_cal, test_df, inst_t, "all test installers")
    ev["ltv_mature"] = ltv_eval(pt_cal, test_df, mature_t, "mature cohorts (true D30)")
    ev["ltv_recent"] = ltv_eval(pt_cal, test_df, recent_t, "recent cohorts (D1-D29, fresh creatives)")
    ev["ltv_all_uncalibrated"] = ltv_eval(pt, test_df, inst_t, "all test installers (raw student)")
    # teacher vs student on mature test installers
    tp = teacher.predict(test_df[mature_t], 30)
    ev["teacher_vs_student_mature"] = {"teacher_r2": M.r2(test_df.ltv_d30[mature_t], tp["total"]), "teacher_gini": M.gini(test_df.ltv_d30[mature_t], tp["total"]),
                                      "student_r2": ev["ltv_mature"]["r2_d30"], "student_gini": ev["ltv_mature"]["gini_d30"],
                                      "note": "teacher sees D0/D1 telemetry (unavailable at bid time); student is impression-time only"}
    if ablation is not None:
        p0 = predict_student(ablation[0], te["cat"], te["cont"], device, amp)
        summ = {arm: {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs])), "runs": [float(r[k]) for r in runs]} for k in runs[0]}
                for arm, runs in abl_runs.items()}
        ev["ablation_no_distill"] = {"recent": ltv_eval(p0, test_df, recent_t, "no-distill recent"), "mature": ltv_eval(p0, test_df, mature_t, "no-distill mature"),
                                     "pipm_auc": M.auc(y_ins, p0["pipm"]), "meta": ablation[1]["meta"], "multi_seed": summ, "n_seeds": len(abl_runs["distill"])}
    ev["baselines"] = lgb_baselines(enc, tr, te, train_df, test_df, cfg)
    ev["baselines"]["student_pipm_auc"] = ev["pipm_raw"]["auc"]
    ev["baselines"]["student_ltv30_gini"] = ev["ltv_all"]["gini_d30"]
    # ---------------------------------------------------------------- 7. shader evaluation
    with torch.no_grad(), amp_ctx(device, amp):
        mu, sg = shader(te["cat"], te["cont"])
    mu, sg = mu.float(), sg.float()
    bids = torch.as_tensor(test_df["logged_bid_ecpm"].to_numpy(np.float32), device=device)
    pwin = lognormal_cdf(bids, mu, sg).cpu().numpy()
    won_t = test_df["won"].to_numpy()
    ev["shader"] = {"censored_nll_test": float(censored_lognormal_nll(mu, sg, te["mkt"], te["won"])), "win_auc": M.auc(won_t, pwin),
                    "win_logloss": M.logloss(won_t, pwin), "win_ece": expected_calibration_error(pwin, won_t), "pred_win_rate": float(pwin.mean()),
                    "actual_win_rate": float(won_t.mean()), "history_last": shist[-1]}
    # ---------------------------------------------------------------- 8. serving engine: auction + latency
    sim = engine.simulate(seed=cfg["seed"])
    save_json(sim, out_dir("metrics") / "auction_benchmark.json")
    ev["auction"] = {k: v for k, v in sim["results"].items()}
    sweep = []                                                   # pacing only matters when the budget binds: sweep budgets x 5 resamples
    for bf in (0.10, 0.15, 0.20, 0.30, 0.50):
        runs = [engine.simulate(n=20000, budget_fraction=bf, seed=sd, apply_live=False)["results"] for sd in range(5)]
        sweep.append({"budget_fraction": bf, **{k: {"net_profit": float(np.mean([r[k]["net_profit"] for r in runs])), "net_profit_std": float(np.std([r[k]["net_profit"] for r in runs])),
                                                  "roas_d30": float(np.mean([r[k]["roas_d30"] for r in runs])), "spend": float(np.mean([r[k]["spend"] for r in runs]))} for k in runs[0]}})
    save_json(sweep, out_dir("metrics") / "auction_budget_sweep.json")
    ev["auction_budget_sweep"] = sweep
    recs = test_df.sample(300, random_state=1)[["publisher_bundle_id", "creative_id", "device_tier", "publisher_genre", "ad_format", "os", "skan_privacy_flag",
                                                 "connection_type", "country_tier", "hour_of_day", "floor_price_ecpm"]].to_dict("records")
    import time as _t
    lat = []
    for r in recs:
        t0 = _t.perf_counter()
        engine.valuate_records([r])
        torch.cuda.synchronize() if device.type == "cuda" else None
        lat.append((_t.perf_counter() - t0) * 1000)
    ev["latency_engine_single_ms"] = latency_percentiles(lat)
    ev["gpu"] = gpu_info()
    save_json(build_flow_examples(test_df, teacher, vcal, mature_t, recent_t), out_dir("metrics") / "flow_examples.json")
    save_json(ev, out_dir("metrics") / "evaluation.json")
    save_json({"student": tinfo, "student_no_distill": None if ablation is None else ablation[1], "shader": shist}, out_dir("metrics") / "training_history.json")
    # flat CSV summary
    rows = []
    for sec in ("ctr", "pipm_raw", "pipm_calibrated"):
        rows += [{"group": sec, "metric": k, "value": v} for k, v in ev[sec].items()]
    for sec in ("ltv_all", "ltv_mature", "ltv_recent"):
        rows += [{"group": sec, "metric": k, "value": v} for k, v in ev[sec].items() if isinstance(v, (int, float))]
    for name, r in sim["results"].items():
        rows += [{"group": f"auction_{name}", "metric": k, "value": v} for k, v in r.items() if isinstance(v, (int, float))]
    for k, v in ev["latency_engine_single_ms"].items():
        rows.append({"group": "latency_engine_single", "metric": k, "value": v})
    pd.DataFrame(rows).to_csv(out_dir("metrics") / "evaluation_summary.csv", index=False)
    # ---------------------------------------------------------------- 9. plots
    ctx = dict(df=df, test_df=test_df, pt=pt_cal, cal_t=cal_t, ev=ev, teacher=teacher, tmet=tmet, hist=tinfo["history"], hist0=None if ablation is None else ablation[1]["history"],
               shist=shist, sim=sim, engine=engine, mature_t=mature_t, recent_t=recent_t, pseudo=pseudo, cfg=cfg)
    render_all(ctx)
    log_gpu_telemetry("pipeline_end")
    summary = {"total_seconds": round(time.time() - t_all, 1), "teacher_d30_r2": tmet["d30"]["r2_raw"], "pipm_auc": ev["pipm_raw"]["auc"],
               "ltv_gini_d30": ev["ltv_all"]["gini_d30"], "auction": {k: {m: v[m] for m in ("net_profit", "roas_d30", "win_rate", "whale_capture_rate")} for k, v in sim["results"].items()}}
    save_json(summary, out_dir("metrics") / "pipeline_summary.json")
    log_event(log, "pipeline complete", **summary)
    return summary


if __name__ == "__main__":
    run()
