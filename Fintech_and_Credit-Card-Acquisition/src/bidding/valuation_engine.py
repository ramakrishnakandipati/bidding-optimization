"""Expected-Approved-Value valuation, GPU surplus-maximising bid shading, PID budget/eCAC pacing and auction replay."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from ..data.features import encode_frame, encode_records
from ..models.calibration_and_fairness import CalibratorSet
from ..models.censored_bid_shader import CensoredBidShader, lognormal_cdf
from ..models.esmm_dcn_ple import ESMMDCNPLE
from ..utils.gpu_utils import get_array_module, get_device, load_config, maybe_compile, out_dir
from .circuit_breaker import CircuitBreaker

DECISIONS = ("BID", "DROP_UNPROFITABLE", "THROTTLED_CIRCUIT_BREAKER")


# ----------------------------------------------------------------------------- shading
@torch.inference_mode()
def shade_bids_torch(mu: torch.Tensor, sigma: torch.Tensor, ev: torch.Tensor, grid_points: int = 256) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """b* = argmax_{b in [0, EV]} (EV - b) * F_win(b|x) evaluated on an (N, G) grid at once. Returns (b*, F(b*), surplus*)."""
    t = torch.linspace(0.0, 1.0, grid_points, device=ev.device).unsqueeze(0)
    grid = t * ev.unsqueeze(1)
    cdf = lognormal_cdf(grid, mu.unsqueeze(1), sigma.unsqueeze(1))
    surplus = (ev.unsqueeze(1) - grid) * cdf
    s, idx = surplus.max(dim=1)
    ar = torch.arange(ev.shape[0], device=ev.device)
    return grid[ar, idx], cdf[ar, idx], s


def shade_bids_cupy(mu: torch.Tensor, sigma: torch.Tensor, ev: torch.Tensor, grid_points: int = 256):
    """Same grid search with CuPy kernels (zero-copy via DLPack). Raises if CuPy is unavailable."""
    import cupy as cp  # type: ignore
    from cupyx.scipy.special import ndtr  # type: ignore
    m, s, e = (cp.from_dlpack(x.contiguous()) for x in (mu, sigma, ev))
    grid = cp.linspace(0.0, 1.0, grid_points, dtype=cp.float32)[None, :] * e[:, None]
    cdf = ndtr((cp.log(cp.maximum(grid, 1e-6)) - m[:, None]) / s[:, None])
    sur = (e[:, None] - grid) * cdf
    idx = sur.argmax(axis=1)
    ar = cp.arange(e.shape[0])
    return tuple(torch.from_dlpack(x) for x in (grid[ar, idx], cdf[ar, idx], sur[ar, idx]))


# ----------------------------------------------------------------------------- PID pacer
class PIDPacer:
    """Closed-loop controller for the shadow multiplier lambda_t: b_final = b* / (1 + lambda_t).

    Error = (spend - planned_spend)/budget  +  w * (eCAC - target)/target.  Positive error (overspend / too-costly
    approvals) raises lambda (bid less); negative error lowers lambda (bid up to 1/(1+lam_min) x b*)."""

    def __init__(self, budget_usd: float, target_ecac_usd: float, kp: float = .9, ki: float = .25, kd: float = .05,
                 lam_min: float = -.25, lam_max: float = 3.0, ecac_weight: float = .5, horizon_hours: float = 24.0) -> None:
        self.budget, self.target, self.kp, self.ki, self.kd = budget_usd, target_ecac_usd, kp, ki, kd
        self.lam_min, self.lam_max, self.w, self.horizon = lam_min, lam_max, ecac_weight, horizon_hours
        self.lam, self._i, self._prev = 0.0, 0.0, 0.0
        self.history: list[dict[str, float]] = []

    def update(self, elapsed_hours: float, spend: float, expected_approvals: float) -> float:
        planned = self.budget * min(elapsed_hours / self.horizon, 1.0)
        e_spend = (spend - planned) / max(self.budget, 1e-9)
        e_cac = 0.0
        if expected_approvals >= 3.0:
            e_cac = float(np.clip((spend / expected_approvals - self.target) / self.target, -1.0, 1.0))
        err = e_spend + self.w * e_cac
        self._i = float(np.clip(self._i + err, -2.0, 2.0))       # anti-windup
        d = err - self._prev
        self._prev = err
        self.lam = float(np.clip(self.kp * err + self.ki * self._i + self.kd * d, self.lam_min, self.lam_max))
        self.history.append({"hour": elapsed_hours, "spend": spend, "planned": planned, "error": err, "lambda": self.lam})
        return self.lam


# ----------------------------------------------------------------------------- engine
class FintechBiddingEngine:
    def __init__(self, cfg: dict, esmm: ESMMDCNPLE, shader: CensoredBidShader, calibrators: CalibratorSet,
                 breaker: CircuitBreaker | None = None, device: torch.device | None = None) -> None:
        self.cfg, self.bcfg = cfg, cfg["bidding"]
        self.device = device or get_device()
        self.calibrators = calibrators
        self.breaker = breaker or CircuitBreaker.from_config(cfg)
        self.lam = 0.0                                   # live pacing multiplier used by the REST API
        self._models: dict[str, tuple[torch.nn.Module, torch.nn.Module]] = {}
        self.xp, self.xp_name = get_array_module(self.bcfg.get("use_cupy", "auto"))
        esmm, shader = esmm.eval(), shader.eval()
        comp = self.bcfg.get("use_torch_compile", "auto")
        self._models[str(self.device)] = (maybe_compile(esmm.to(self.device), comp), maybe_compile(shader.to(self.device), comp))
        self._cpu_src = (esmm, shader)
        self.fast_device = self.device
        self.load_status = {"esmm": True, "shader": True, "calibrators": True}
        self.warm_latency_ms: float | None = None

    # ---------------- construction
    @classmethod
    def from_artifacts(cls, cfg: dict | None = None, device: torch.device | None = None) -> "FintechBiddingEngine":
        cfg = cfg or load_config()
        md = out_dir("models")
        meta = json.loads((md / "model_meta.json").read_text())
        esmm = ESMMDCNPLE(**meta["esmm_kwargs"])
        esmm.load_state_dict(torch.load(md / "esmm_dcn_ple.pt", map_location="cpu"))
        shader = CensoredBidShader(**meta["shader_kwargs"])
        shader.load_state_dict(torch.load(md / "censored_bid_shader.pt", map_location="cpu"))
        eng = cls(cfg, esmm, shader, CalibratorSet.load(md / "calibrators.joblib"), device=device)
        oe = out_dir("metrics") / "publisher_oe.json"
        if oe.exists():
            for r in json.loads(oe.read_text()).get("seed_events", []):
                eng.breaker.record(r["publisher"], r["ssp"], r["expected"], r["observed"], r["n"])
        return eng

    def _models_on(self, device: torch.device):
        key = str(device)
        if key not in self._models:
            import copy
            self._models[key] = tuple(copy.deepcopy(m).to(device).eval() for m in self._cpu_src)  # type: ignore[assignment]
        return self._models[key]

    # ---------------- scoring
    @torch.inference_mode()
    def score(self, cat: np.ndarray, cont: np.ndarray, device: torch.device | None = None) -> dict[str, torch.Tensor]:
        dev = device or self.device
        esmm, shader = self._models_on(dev)
        c, x = torch.from_numpy(cat).to(dev, non_blocking=True), torch.from_numpy(cont).to(dev, non_blocking=True)
        p = esmm.predict(c, x)
        p_ctr = self.calibrators.apply("ctr", p["p_ctr"]).clamp(1e-5, 1)
        p_cvr = self.calibrators.apply("cvr", p["p_cvr"]).clamp(1e-4, 1)
        p_apr = self.calibrators.apply("approval", p["p_approval"]).clamp(1e-4, 1)
        mu, sigma = shader(c, x)
        ev = 1000.0 * p_ctr * p_cvr * p_apr * p["bounty"]          # gross V_imp expressed per 1000 impressions (CPM)
        return {"p_ctr": p_ctr, "p_cvr": p_cvr, "p_approval": p_apr, "bounty": p["bounty"], "ev_cpm": ev, "mu": mu, "sigma": sigma,
                "raw_ctr": p["p_ctr"], "raw_cvr": p["p_cvr"], "raw_approval": p["p_approval"]}

    def shade(self, s: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        G = int(self.bcfg["grid_points"])
        if self.xp_name == "cupy" and s["ev_cpm"].is_cuda:
            try:
                return shade_bids_cupy(s["mu"], s["sigma"], s["ev_cpm"], G)
            except Exception:  # pragma: no cover - CuPy missing / DLPack mismatch -> torch fallback
                self.xp_name = "torch"
        return shade_bids_torch(s["mu"], s["sigma"], s["ev_cpm"], G)

    @torch.inference_mode()
    def decide(self, s: dict[str, torch.Tensor], lam: float | torch.Tensor, mult: np.ndarray | None = None,
               throttled: np.ndarray | None = None) -> dict[str, np.ndarray]:
        b_star, w_star, sur_star = self.shade(s)
        lam_t = torch.as_tensor(lam, device=b_star.device, dtype=b_star.dtype)
        m = torch.ones_like(b_star) if mult is None else torch.from_numpy(mult).to(b_star.device)
        final = torch.minimum(b_star / (1.0 + lam_t) * m, s["ev_cpm"]).clamp(0, self.bcfg["bid_cap_cpm"])
        w_final = lognormal_cdf(final, s["mu"], s["sigma"])
        pack = torch.stack([b_star, w_star, sur_star, final, w_final, (s["ev_cpm"] - final) * w_final], 1).float().cpu().numpy()
        n = pack[:, 0].shape[0]
        thr = np.zeros(n, bool) if throttled is None else throttled
        unprofitable = (pack[:, 2] < self.bcfg["min_surplus_cpm"]) | (pack[:, 3] <= 0)
        code = np.where(thr, 2, np.where(unprofitable, 1, 0))
        final_bid = np.where(code == 0, pack[:, 3], 0.0)
        return {"b_star": pack[:, 0], "win_prob_star": pack[:, 1], "surplus_star": pack[:, 2], "final_bid": final_bid,
                "win_prob": np.where(code == 0, pack[:, 4], 0.0), "exp_surplus": np.where(code == 0, pack[:, 5], 0.0), "code": code}

    # ---------------- request-level API
    def bid_records(self, records: list[dict], lam: float | None = None, include_curves: bool = False,
                    use_breaker: bool = True, device: torch.device | None = None) -> list[dict[str, Any]]:
        t0 = time.perf_counter_ns()
        dev = device or (self.fast_device if len(records) <= 8 else self.device)
        cat, cont = encode_records(records)
        s = self.score(cat, cont, dev)
        pubs, ssps = [r["publisher_category"] for r in records], [r["ssp_id"] for r in records]
        mult, thr = self.breaker.multipliers(pubs, ssps) if use_breaker else (None, None)
        d = self.decide(s, self.lam if lam is None else lam, mult, thr)
        lat_ms = (time.perf_counter_ns() - t0) / 1e6
        host = {k: v.float().cpu().numpy() for k, v in s.items()}
        out = []
        for i, r in enumerate(records):
            st = self.breaker.status(pubs[i], ssps[i]) if use_breaker else {"status": "OK", "multiplier": 1.0, "oe_ratio": None}
            rec = {"request_id": r.get("request_id"), "pCTR": float(host["p_ctr"][i]), "pCVR": float(host["p_cvr"][i]),
                   "pApproval": float(host["p_approval"][i]), "expected_bounty": float(host["bounty"][i]),
                   "gross_ev_cpm": float(host["ev_cpm"][i]), "optimal_shaded_bid_cpm": float(d["b_star"][i]),
                   "final_paced_bid_cpm": float(d["final_bid"][i]), "win_probability": float(d["win_prob"][i]),
                   "expected_surplus_cpm": float(d["exp_surplus"][i]), "bid_decision": DECISIONS[int(d["code"][i])],
                   "pacing_lambda": float(self.lam if lam is None else lam), "circuit_breaker": st,
                   "inference_latency_ms": round(lat_ms if len(records) == 1 else lat_ms / len(records), 4)}
            if include_curves:
                rec["curves"] = self.curve(float(host["ev_cpm"][i]), float(host["mu"][i]), float(host["sigma"][i]))
            out.append(rec)
        return out

    def trace(self, record: dict, lam: float | None = None, simulate_oe: float | None = None) -> dict[str, Any]:
        """Stage-by-stage explanation of one bid decision (features -> heads -> calibration -> EV -> clearing price ->
        shading -> PID -> breaker -> decision). `simulate_oe` evaluates the breaker what-if without mutating its state."""
        from ..data.features import CAT_COLS, CONT_COLS
        t0 = time.perf_counter_ns()
        cat, cont = encode_records([record])
        s = self.score(cat, cont, self.fast_device)
        h = {k: float(v[0]) for k, v in s.items()}
        lam_v = float(self.lam if lam is None else lam)
        pub, ssp = record["publisher_category"], record["ssp_id"]
        if simulate_oe is not None:
            st, mult = self.breaker._classify(simulate_oe)
            status = {"status": st, "multiplier": mult, "oe_ratio": simulate_oe, "simulated": True}
        else:
            status = {**self.breaker.status(pub, ssp), "simulated": False}
        d = self.decide(s, lam_v, np.array([status["multiplier"]], np.float32), np.array([status["status"] == "THROTTLE"]))
        paced = min(h["ev_cpm"], d["b_star"][0] / (1 + lam_v))
        post_breaker = paced * status["multiplier"]
        lat = (time.perf_counter_ns() - t0) / 1e6
        wp = lambda b: float(lognormal_cdf(torch.tensor(b), torch.tensor(h["mu"]), torch.tensor(h["sigma"])))  # noqa: E731
        return {
            "features": {"categorical": {c: record[c] for c in CAT_COLS}, "continuous": {c: record[c] for c in CONT_COLS if c in record},
                         "encoded_width": int(cat.shape[1] + cont.shape[1]), "protected_attributes_used": False},
            "heads_raw": {"pCTR": h["raw_ctr"], "pCVR": h["raw_cvr"], "pApproval": h["raw_approval"], "bounty_usd": h["bounty"]},
            "heads_calibrated": {"pCTR": h["p_ctr"], "pCVR": h["p_cvr"], "pApproval": h["p_approval"], "bounty_usd": h["bounty"]},
            "valuation": {"p_click_app_approve": h["p_ctr"] * h["p_cvr"] * h["p_approval"], "value_per_impression_usd": h["ev_cpm"] / 1000,
                          "gross_ev_cpm": h["ev_cpm"]},
            "clearing_price": {"mu": h["mu"], "sigma": h["sigma"], "median_cpm": float(np.exp(h["mu"])),
                               "p90_cpm": float(np.exp(h["mu"] + 1.2816 * h["sigma"]))},
            "shading": {"b_star_cpm": float(d["b_star"][0]), "win_prob_at_b_star": float(d["win_prob_star"][0]),
                        "expected_surplus_cpm": float(d["surplus_star"][0]), "shading_discount_pct": 100 * (1 - float(d["b_star"][0]) / max(h["ev_cpm"], 1e-9))},
            "pacing": {"lambda": lam_v, "paced_bid_cpm": float(paced), "win_prob": wp(paced) if paced > 0 else 0.0},
            "breaker": {**status, "bid_after_breaker_cpm": float(post_breaker)},
            "decision": {"bid_decision": DECISIONS[int(d["code"][0])], "final_bid_cpm": float(d["final_bid"][0]), "win_probability": float(d["win_prob"][0]),
                         "expected_surplus_cpm": float(d["exp_surplus"][0]), "min_surplus_cpm": self.bcfg["min_surplus_cpm"]},
            "curves": self.curve(h["ev_cpm"], h["mu"], h["sigma"]), "latency_ms": round(lat, 3), "device": str(self.fast_device)}

    def curve(self, ev_cpm: float, mu: float, sigma: float, points: int = 120) -> dict[str, list[float]]:
        """Clearing-price CDF and surplus curve (for the UI), computed on the engine device."""
        hi = max(ev_cpm, float(np.exp(mu + 3 * sigma)) * 1.0)
        b = torch.linspace(1e-3, hi, points, device=self.device)
        cdf = lognormal_cdf(b, torch.tensor(mu, device=self.device), torch.tensor(sigma, device=self.device))
        sur = (ev_cpm - b).clamp_min(0) * cdf
        return {"bid_cpm": b.cpu().tolist(), "win_prob": cdf.cpu().tolist(), "surplus_cpm": sur.cpu().tolist(),
                "ev_cpm": ev_cpm, "mu": mu, "sigma": sigma}

    # ---------------- warm-up / device routing
    def warmup(self, n: int = 40) -> float:
        probe = [{"publisher_category": "Travel_Rewards", "ssp_id": "ssp_alpha", "ad_slot_position": "above_fold",
                  "device_tier": "high", "os_type": "ios", "estimated_liquidity_bucket": "high", "clean_room_match_flag": 1,
                  "hour_of_day": 20, "is_weekend": 0, "content_credit_intent_score": .7, "in_market_travel_propensity": .6,
                  "historical_publisher_approval_index": .45}]
        timings: dict[str, float] = {}
        cands = [self.device] + ([torch.device("cpu")] if self.device.type == "cuda" else [])
        for dev in cands:
            for _ in range(8):
                self.bid_records(probe, device=dev)
            ts = []
            for _ in range(n):
                t = time.perf_counter_ns()
                self.bid_records(probe, device=dev)
                ts.append((time.perf_counter_ns() - t) / 1e6)
            timings[str(dev)] = float(np.median(ts))
        best = min(timings, key=timings.get)
        self.fast_device = torch.device(best)
        self.warm_latency_ms = timings[best]
        self.warmup_timings_ms = timings
        return self.warm_latency_ms

    def health(self) -> dict[str, Any]:
        from ..utils.gpu_utils import device_info
        return {**device_info(), "model_loaded": self.load_status, "warm_inference_latency_ms": self.warm_latency_ms,
                "single_request_device": str(self.fast_device), "grid_backend": self.xp_name if self.xp_name == "cupy" else "torch",
                "warmup_timings_ms": getattr(self, "warmup_timings_ms", {})}


# ----------------------------------------------------------------------------- counterfactual replay
def _kpis(spend: float, won: int, clicks: int, apps: int, approved: int, revenue: float, n: int) -> dict[str, float]:
    return {"impressions_offered": n, "impressions_won": won, "spend_usd": spend, "clicks": clicks, "applications": apps,
            "approved_cards": approved, "ecac_usd": spend / approved if approved else None,
            "cost_per_application_usd": spend / apps if apps else None, "issuer_revenue_usd": revenue,
            "net_issuer_profit_usd": revenue - spend, "win_rate": won / max(n, 1)}


def simulate_auction_replay(engine: FintechBiddingEngine, df: pd.DataFrame, n: int = 20000, seed: int = 7,
                            budget_usd: float | None = None, budget_fraction: float = 0.4, use_breaker: bool = True) -> dict[str, Any]:
    """Counterfactual first-price replay on held-out traffic with simulator ground-truth outcomes.

    Naive CPA bidder : bid = pCTR * pCVR * CPA_target (ignores pApproval), no shading, hard budget stop.
    Approval-aware   : EV = pCTR*pCVR*pApproval*bounty -> surplus-max shading -> PID pacing -> circuit breaker."""
    cfg = engine.cfg
    rng = np.random.default_rng(seed)
    d = df.iloc[rng.choice(len(df), size=min(n, len(df)), replace=False)].sort_values(["hour_of_day", "event_ts_hours"]).reset_index(drop=True)
    cat, cont = encode_frame(d)
    s = engine.score(cat, cont)
    p_ctr, p_cvr, p_apr = (s[k].float().cpu().numpy() for k in ("p_ctr", "p_cvr", "p_approval"))
    z = d["truth_clearing_price_cpm"].to_numpy()
    click, app = d["click"].to_numpy(bool), d["application"].to_numpy(bool)
    appr, bounty = d["truth_approved"].to_numpy(bool), d["truth_bounty_usd"].to_numpy()
    pubs, ssps = d["publisher_category"].to_numpy(), d["ssp_id"].to_numpy()
    hours = d["hour_of_day"].to_numpy()
    cap = cfg["bidding"]["bid_cap_cpm"]
    naive_bid = np.minimum(1000 * p_ctr * p_cvr * cfg["bidding"]["naive_cpa_target_usd"], cap)
    naive_wins = naive_bid >= z
    budget = budget_usd if budget_usd else budget_fraction * float((naive_bid[naive_wins] / 1000).sum())
    budget = max(budget, 1.0)

    def run_budget(bid: np.ndarray, idx: np.ndarray, spent: float) -> np.ndarray:
        """Wins within an hour, truncated by the remaining budget (first-price: pay own bid)."""
        w = idx[(bid[idx] >= z[idx]) & (bid[idx] > 0)]
        cost = np.cumsum(bid[w] / 1000)
        return w[spent + cost <= budget]

    def tally(won_idx: np.ndarray, bid: np.ndarray) -> dict[str, Any]:
        sp = float((bid[won_idx] / 1000).sum())
        return _kpis(sp, len(won_idx), int(click[won_idx].sum()), int(app[won_idx].sum()), int(appr[won_idx].sum()),
                     float(bounty[won_idx].sum()), len(d))

    # naive
    spent, won_n = 0.0, []
    for h in range(24):
        idx = np.where(hours == h)[0]
        w = run_budget(naive_bid, idx, spent)
        spent += float((naive_bid[w] / 1000).sum())
        won_n.append(w)
    won_n = np.concatenate(won_n) if won_n else np.array([], int)

    # approval-aware
    pacer = PIDPacer(budget, cfg["pid"]["target_ecac_usd"], cfg["pid"]["kp"], cfg["pid"]["ki"], cfg["pid"]["kd"], cfg["pid"]["lam_min"],
                     cfg["pid"]["lam_max"], cfg["pid"]["ecac_weight"], cfg["pid"]["horizon_hours"])
    br = CircuitBreaker.from_config(cfg) if use_breaker else None
    spent, exp_appr, won_a, hourly = 0.0, 0.0, [], []
    final_bid = np.zeros(len(d))
    lam = 0.0
    for h in range(24):
        idx = np.where(hours == h)[0]
        if len(idx) == 0:
            continue
        sub = {k: v[idx] for k, v in s.items()}
        mult, thr = br.multipliers(pubs[idx], ssps[idx]) if br else (None, None)
        dec = engine.decide(sub, lam, mult, thr)
        final_bid[idx] = dec["final_bid"]
        w = run_budget(final_bid, idx, spent)
        spent += float((final_bid[w] / 1000).sum())
        exp_appr += float((p_ctr[w] * p_cvr[w] * p_apr[w]).sum())
        won_a.append(w)
        if br is not None:                                  # decided applications feed the OE monitor
            a = w[app[w]]
            if len(a):
                br.record_batch(pubs[a], ssps[a], p_apr[a], appr[a].astype(float))
        lam = pacer.update(h + 1, spent, exp_appr)
        hourly.append({"hour": h, "spend_usd": spent, "planned_usd": budget * (h + 1) / 24, "lambda": lam, "bids": int((dec["code"] == 0).sum())})
    won_a = np.concatenate(won_a) if won_a else np.array([], int)

    def by_pub(won_idx: np.ndarray, bid: np.ndarray) -> dict[str, Any]:
        out = {}
        for p in np.unique(pubs):
            m = won_idx[pubs[won_idx] == p]
            out[str(p)] = {"won": int(len(m)), "spend_usd": float((bid[m] / 1000).sum()), "clicks": int(click[m].sum()),
                           "applications": int(app[m].sum()), "approved_cards": int(appr[m].sum()), "revenue_usd": float(bounty[m].sum())}
        return out

    naive, aware = tally(won_n, naive_bid), tally(won_a, final_bid)
    return {"n_impressions": len(d), "budget_usd": budget, "seed": seed,
            "naive_cpa": naive, "approval_aware": aware, "naive_by_publisher": by_pub(won_n, naive_bid),
            "aware_by_publisher": by_pub(won_a, final_bid), "pid_trace": hourly,
            "circuit_breaker_events": [r for r in (br.snapshot() if br else []) if r["status"] != "OK"],
            "uplift": {"ecac_reduction_pct": None if not (naive["ecac_usd"] and aware["ecac_usd"]) else 100 * (1 - aware["ecac_usd"] / naive["ecac_usd"]),
                       "net_profit_delta_usd": aware["net_issuer_profit_usd"] - naive["net_issuer_profit_usd"]}}
