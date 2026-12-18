"""Single-command end-to-end pipeline: data -> GPU curves -> forecasters -> GPU solver -> SAC -> evaluation -> plots/report."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.device import load_config, get_device, seed_everything, device_info, log_vram, ROOT
from src.utils.logger import get_logger
from src.data.synthetic_generator import generate, save_all, eda_plots
from src.models import response_curves as rc
from src.models import traffic_forecaster as tf
from src.models import portfolio_solver as ps
from src.models.auction_env import VecAuctionEnv, build_campaign_stats
from src.models.rl_pacing_agent import train_sac
from src.models.evaluator import evaluate, plot_eval


def main(quick=False, skip_train=False):
    cfg = load_config(); seed_everything(cfg["seed"]); dev = get_device(); log = get_logger()
    T0 = time.time(); stage_t = {}
    P = lambda k: ROOT / cfg["paths"][k]
    for k in cfg["paths"]: P(k).mkdir(parents=True, exist_ok=True)
    log.info("device=%s", device_info()); metrics = {"device": device_info(), "quick": quick}
    names = cfg["data"]["channels"]; tic = lambda: time.time()

    # ---------------------------------------------------------------- 1. data
    t = tic()
    df, camp, tens = generate(cfg)
    train, val = save_all(cfg, df, camp, tens, ROOT, log); eda_plots(df, camp, ROOT, cfg)
    N, D = len(camp), cfg["data"]["n_days"]; tr_days = D - cfg["data"]["val_days"]
    stats = build_campaign_stats(df, camp); stats.to_parquet(P("data") / "campaign_stats.parquet")
    stage_t["data"] = time.time() - t
    metrics["data"] = {"rows": len(df), "campaigns": N, "days": D, "total_spend": float(df.spend.sum()), "total_revenue": float(df.revenue.sum())}

    # ---------------------------------------------------------------- 2. response curves (GPU)
    t = tic(); c = cfg["curves"]
    cs, loss = rc.fit_curves(tens["bid"][:, :tr_days], tens["rev_d"][:, :tr_days], tens["cost_d"][:, :tr_days], dev,
                             epochs=100 if quick else c["epochs"], lr=c["lr"], lbfgs_iters=c["lbfgs_iters"], gamma_max=c["gamma_max"], logger=log)
    truth = dict(vmax=camp.vmax.values, K=camp.K.values, gamma=camp.gamma.values,
                 c=camp.spend0.values / camp.b0.values ** camp.eta.values, eta=camp.eta.values)
    grid = (np.linspace(0.4, 2.5, 12)[None, :] * camp.b0.values[:, None]).astype(np.float32)
    metrics["response_curves"] = rc.fit_quality(cs, truth, grid) | {"fit_seconds": time.time() - t, "device": str(dev)}
    torch.save(cs.state(), P("models") / "response_curves.pt")
    plot_curves(cs, camp, tens, names, P("plots"), tr_days)
    stage_t["curves"] = time.time() - t; log_vram(log, "curves")

    # ---------------------------------------------------------------- 3. forecasters
    t = tic(); f = cfg["forecaster"]
    A, Q = tens["auctions"].reshape(N, -1), tens["pcvr"].reshape(N, -1)
    if quick: f["epochs"] = 4; f["xgb"]["n_estimators"] = 80
    xg = tf.train_xgb(A, Q, cfg, tr_days, log)
    xa, xq = tf.xgb_forecast_days(xg, A, Q, tr_days, D - tr_days)
    ta, tq = A[:, tr_days * 24:], Q[:, tr_days * 24:]
    lstm, lcurve = tf.train_lstm(A, Q, cfg, dev, log, tr_days)
    la, lq = [], []
    for d in range(tr_days, D):
        v, p = tf.lstm_forecast(lstm, A[:, d * 24 - 168:d * 24], Q[:, d * 24 - 168:d * 24], cfg, dev, end_day=d); la.append(v); lq.append(p)
    la, lq = np.concatenate(la, 1), np.concatenate(lq, 1)
    metrics["forecasting"] = {"xgboost_gpu": {"device": xg["device"], "wape_volume": tf.wape(xa, ta), "wape_pcvr": tf.wape(xq, tq), "mape_volume": tf.mape(xa, ta)},
                              "lstm_attention": {"wape_volume": tf.wape(la, ta), "wape_pcvr": tf.wape(lq, tq), "mape_volume": tf.mape(la, ta)}}
    torch.save(lstm.state_dict(), P("models") / "lstm_forecaster.pt"); xg["vol"].save_model(str(P("models") / "xgb_volume.json")); xg["pcvr"].save_model(str(P("models") / "xgb_pcvr.json"))
    s_star = tf.ideal_spend_trajectory(la[:, -24:], lq[:, -24:], 1.0)
    np.save(P("data") / "ideal_spend_fraction_last_day.npy", s_star)
    plot_forecast(la, lq, xa, xq, ta, tq, camp, names, P("plots"), s_star, lcurve)
    stage_t["forecast"] = time.time() - t; log.info("forecast metrics %s", metrics["forecasting"])
    fc_noise = float(np.clip(1.25 * metrics["forecasting"]["lstm_attention"]["wape_volume"], 0.05, 0.2))

    # ---------------------------------------------------------------- 4. macro solver
    t = tic(); s = cfg["solver"]; ch = camp.channel_id.values
    sbd = [s["channel_share"][n] for n in names]; B = s["total_budget"]
    base = ps.baseline_scaled_bids(cs, camp.b0.values, B, s["bid_min"], s["bid_max"])
    dual = ps.dual_bisection_solve(cs, B, s["bid_min"], s["bid_max"])
    pgd = ps.primal_dual_solve(cs, B, ch, 3, sbd, bmin=s["bid_min"], bmax=s["bid_max"], iters=s["pgd_iters"], tol=s["tol"], init=dual)
    kd, kp = ps.kkt_report(cs, dual, ch, 3), ps.kkt_report(cs, pgd, ch, 3, sbd)
    res = {"budget": B, "share_bounds": dict(zip(names, sbd)),
           "baseline": {"revenue": base["total_revenue"], "cost": base["total_cost"], "channels": ps.channel_summary(base, ch, 3, names)},
           "dual_bisection_unconstrained_channels": {"revenue": dual["total_revenue"], "cost": dual["total_cost"], "lambda": dual["lambda"], "seconds": dual["solve_seconds"],
                                                     "kkt": kd, "channels": ps.channel_summary(dual, ch, 3, names)},
           "primal_dual_pgd_constrained": {"revenue": pgd["total_revenue"], "cost": pgd["total_cost"], "lambda": pgd["lambda"], "seconds": pgd["solve_seconds"], "iters": pgd["iters"],
                                           "mu_hi": pgd["mu_hi"], "mu_lo": pgd["mu_lo"], "kkt": kp, "channels": ps.channel_summary(pgd, ch, 3, names)}}
    res["revenue_lift_vs_baseline_pct"] = {"dual": 100 * (dual["total_revenue"] / base["total_revenue"] - 1), "pgd": 100 * (pgd["total_revenue"] / base["total_revenue"] - 1)}
    res["benchmark"] = solver_benchmark(cs, s, dev, log)
    metrics["portfolio"] = res
    pd.DataFrame({"campaign_id": camp.campaign_id, "channel_id": ch, "base_bid": camp.b0, "bid_baseline_scaled": base["b"].cpu().numpy(),
                  "bid_optimal_dual": dual["b"].cpu().numpy(), "bid_optimal_constrained": pgd["b"].cpu().numpy(),
                  "expected_cost": pgd["cost_i"].cpu().numpy(), "expected_revenue": pgd["revenue_i"].cpu().numpy()}).to_parquet(P("data") / "portfolio_bids.parquet")
    plot_portfolio(base, dual, pgd, cs, ch, names, sbd, P("plots"))
    stage_t["solver"] = time.time() - t; log.info("solver: lift dual=%.2f%% pgd=%.2f%%", *res["revenue_lift_vs_baseline_pct"].values())

    # ---------------------------------------------------------------- 5. SAC training
    t = tic(); env = VecAuctionEnv(cfg, dev); g = torch.Generator(device=dev); g.manual_seed(cfg["seed"])
    mk_train = lambda n: env.make_scenarios(stats, tens["profiles"], n, g, fc_noise=fc_noise, stress_frac=0.3)
    ck = P("models") / "sac_actor.pt"
    from src.models.rl_pacing_agent import SACAgent
    if skip_train and ck.exists():
        agent = SACAgent(cfg, dev).load(ck); curve = json.loads((P("metrics") / "sac_training_curve.json").read_text())
    else:
        agent, curve = train_sac(cfg, env, mk_train, dev, iterations=400 if quick else None, logger=log)
        agent.save(ck); (P("metrics") / "sac_training_curve.json").write_text(json.dumps(curve), encoding="utf-8")
    stage_t["sac_train"] = time.time() - t; log_vram(log, "sac")

    # ---------------------------------------------------------------- 6. evaluation
    t = tic()
    mk_eval = lambda n, gg, stress: env.make_scenarios(stats, tens["profiles"], n, gg, stress=stress, fc_noise=fc_noise)
    report, raw = evaluate(cfg, env, mk_eval, agent, ROOT, n=512 if quick else 2048, logger=log)
    plot_eval(report, raw, cfg, ROOT, curve)
    metrics["evaluation"] = report; stage_t["evaluation"] = time.time() - t
    metrics["env_forecast_noise"] = fc_noise
    metrics["stage_seconds"] = stage_t; metrics["total_seconds"] = time.time() - T0
    (P("metrics") / "pipeline_metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    from src.models.flows import build_flows
    from src.utils.runtime import Runtime
    fl = build_flows(cfg, Runtime()); log.info("flows: %d/%d checks passed", fl["overall"]["checks_passed"], fl["overall"]["checks_total"])
    log.info("DONE in %.1fs  stages=%s", metrics["total_seconds"], {k: round(v, 1) for k, v in stage_t.items()})


# ---------------------------------------------------------------------------- helpers
def solver_benchmark(cs, s, dev, log):
    out = []
    rng = torch.Generator().manual_seed(0)
    st = cs.state()
    for n in s["benchmark_sizes"]:
        idx = torch.randint(0, cs.n, (n,), generator=rng)
        jit = lambda: torch.exp(0.05 * torch.randn(n, generator=rng))
        big = rc.CurveSet(st["vmax"][idx] * jit(), st["K"][idx] * jit(), st["gamma"][idx], st["c"][idx] * jit(), st["eta"][idx])
        B = s["total_budget"] * n / cs.n
        row = {"entities": n}
        for d in ([dev] if dev.type == "cpu" else [dev, torch.device("cpu")]):
            c = big.to(d)
            ps.dual_bisection_solve(c, B, s["bid_min"], s["bid_max"], device=d)           # warm-up
            t0 = time.perf_counter(); r = ps.dual_bisection_solve(c, B, s["bid_min"], s["bid_max"], device=d)
            row[f"dual_{d.type}_ms"] = 1000 * (time.perf_counter() - t0)
            row[f"dual_{d.type}_mroas_cv"] = ps.kkt_report(c, r, torch.zeros(n, dtype=torch.long), 1)["mroas_cv_interior"]
        out.append(row); log.info("benchmark %s", row)
    return out


def plot_curves(cs, camp, tens, names, pl, tr_days):
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    for c in range(3):
        i = int(camp.index[camp.channel_id == c][0])
        b = torch.linspace(0.05, 6 * float(camp.b0[i]), 200, device=cs.vmax.device)
        one = rc.CurveSet(*[getattr(cs, k)[i:i + 1] for k in ("vmax", "K", "gamma", "c", "eta")])
        bb = b[:, None]
        R, C, mr = one.revenue(bb)[:, 0].cpu(), one.cost(bb)[:, 0].cpu(), one.mroas(bb)[:, 0].cpu()
        ax[0, c].scatter(tens["bid"][i, :tr_days], tens["rev_d"][i, :tr_days], s=8, alpha=.5, label="observed R")
        ax[0, c].plot(b.cpu(), R, "r", label="fit R(b)"); ax2 = ax[0, c].twinx(); ax2.plot(b.cpu(), C, "g--", label="fit C(b)")
        ax[0, c].set_title(f"{names[c]} - campaign {i}"); ax[0, c].set_xlabel("bid"); ax[0, c].legend(loc="upper left", fontsize=7)
        ax[1, c].plot(R_x := C.numpy(), mr.numpy()); ax[1, c].set_xlabel("daily spend C(b)"); ax[1, c].set_ylabel("mROAS"); ax[1, c].set_yscale("log"); ax[1, c].set_title("marginal ROAS")
    fig.tight_layout(); fig.savefig(pl / "response_curves.png", dpi=120); plt.close(fig)


def plot_forecast(la, lq, xa, xq, ta, tq, camp, names, pl, s_star, lcurve):
    fig, ax = plt.subplots(2, 3, figsize=(17, 8))
    for c in range(3):
        i = int(camp.index[camp.channel_id == c][0])
        ax[0, c].plot(ta[i, :72], "k", label="actual"); ax[0, c].plot(la[i, :72], label="LSTM-attn"); ax[0, c].plot(xa[i, :72], label="XGB-GPU")
        ax[0, c].set_title(f"Volume - {names[c]}"); ax[0, c].legend(fontsize=7)
        ax[1, c].plot(tq[i, :72], "k"); ax[1, c].plot(lq[i, :72]); ax[1, c].plot(xq[i, :72]); ax[1, c].set_title("pCVR")
    fig.tight_layout(); fig.savefig(pl / "forecast_comparison.png", dpi=120); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for c in range(3):
        i = int(camp.index[camp.channel_id == c][0]); ax[0].plot(s_star[i], label=names[c])
    ax[0].plot(np.arange(24) / 23, label="flat"); ax[0].plot((np.arange(24) + 1) / 24, "k--", label="flat spend"); ax[0].set_title("Opportunity-weighted ideal cumulative spend S*"); ax[0].legend(fontsize=7)
    ax[1].plot([e[1] for e in lcurve], label="train"); ax[1].plot([e[2] for e in lcurve], label="val"); ax[1].set_title("LSTM-attention training loss"); ax[1].legend()
    fig.tight_layout(); fig.savefig(pl / "ideal_spend_trajectory.png", dpi=120); plt.close(fig)


def plot_portfolio(base, dual, pgd, cs, ch, names, sbd, pl):
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    x = np.arange(3); w = 0.27
    for j, (r, lab) in enumerate(((base, "Baseline (scaled bids)"), (dual, "Dual bisection"), (pgd, "Primal-dual (share limits)"))):
        sh = [float(r["cost_i"][torch.as_tensor(ch, device=r["b"].device) == k].sum() / r["total_cost"]) for k in range(3)]
        ax[0].bar(x + (j - 1) * w, sh, w, label=lab)
    for k in range(3): ax[0].hlines(sbd[k], k - .4, k + .4, colors="k", linestyles=":")
    ax[0].set_xticks(x); ax[0].set_xticklabels([n.split("/")[0] for n in names]); ax[0].set_title("Channel budget share (dotted = guardrails)"); ax[0].legend(fontsize=7)
    for j, (r, lab) in enumerate(((base, "Baseline"), (dual, "Dual"), (pgd, "Primal-dual"))):
        c = ps._to64(cs, r["b"].device); mr = (r.get("w", 1.0) * c.mroas(r["b"])).cpu().numpy()
        ax[1].bar(x + (j - 1) * w, [mr[ch == k].mean() for k in range(3)], w, yerr=[mr[ch == k].std() for k in range(3)], label=lab, capsize=2)
    ax[1].set_xticks(x); ax[1].set_xticklabels([n.split("/")[0] for n in names]); ax[1].set_title("Mean mROAS per channel (error bar = std)"); ax[1].legend(fontsize=7)
    ax[2].bar(["Baseline", "Dual", "Primal-dual"], [base["total_revenue"], dual["total_revenue"], pgd["total_revenue"]], color=["#9aa0a6", "#0f9d58", "#4285f4"])
    ax[2].set_title("Expected daily revenue"); ax[2].set_ylim(min(base["total_revenue"], pgd["total_revenue"]) * 0.95)
    fig.tight_layout(); fig.savefig(pl / "portfolio_optimization.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args(); main(a.quick, a.skip_train)
