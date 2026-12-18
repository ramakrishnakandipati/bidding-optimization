"""Real-time uplift bidding engine: quadrant classification, suppression/blocking, shading, PID pacing."""
import json
import time
import uuid
from pathlib import Path
import numpy as np
import joblib

from ..utils.config import load_config, out_dir

QUAD_CODES = np.array(["PERSUADABLE", "SURE_THING", "LOST_CAUSE", "SLEEPING_DOG"])
PERSUADABLE, SURE_THING, LOST_CAUSE, SLEEPING_DOG = 0, 1, 2, 3
SHADE_CLEARING_MULT = 1.15  # never bid more than 15% over the predicted clearing price (first price)

DEFAULTS = {"days_since_last_visit": 14.0, "cart_abandonment_value": 0.0, "prior_orders_90d": 0,
            "loyalty_tier": 0, "is_branded_search_user": 0, "organic_pageviews_7d": 3,
            "ad_impressions_7d": 1, "ad_clicks_30d": 0, "hours_since_last_ad": 48.0,
            "device_type": 0, "publisher_quality_score": 0.6, "hour_of_day": 12, "geo_tier": 2,
            "market_clearing_cpm": 5.0, "predicted_margin_rate": 0.3}


def classify(mu0, tau_cal, b):
    """Vectorised quadrant rules (SLEEPING_DOG checked first)."""
    mu0, tau_cal = np.asarray(mu0, float), np.asarray(tau_cal, float)
    q = np.full(mu0.shape, LOST_CAUSE, dtype=int)
    high_base = mu0 > b["p0_sure"]
    q[(tau_cal >= b["tau_min"]) & ~high_base] = PERSUADABLE
    # high organic baseline but clear incremental effect: still worth paying for
    q[high_base & (tau_cal >= b["tau_sure"])] = PERSUADABLE
    q[high_base & (tau_cal < b["tau_sure"])] = SURE_THING
    # negative lift beyond the noise tolerance. A high-organic-baseline user stays a Sure Thing (same zero
    # bid) unless the negative effect is large (< 3x the tolerance): organic intent explains the noise.
    dog = (tau_cal < b.get("tau_block", 0.0)) & (~high_base | (tau_cal < 3 * b.get("tau_block", 0.0)))
    q[dog] = SLEEPING_DOG
    return q


def shade_bid(value_cpm, clearing, b):
    """First-price shading: bid below value, and never far above the predicted clearing price."""
    s = np.minimum(value_cpm * (1.0 - b["shading_alpha"]), clearing * SHADE_CLEARING_MULT)
    return np.where(value_cpm > 0, np.clip(s, b["min_cpm"], b["max_cpm"]), 0.0)


def value_cpm_from(signal, V, lam, b):
    """Per-impression expected value -> CPM. signal = uplift tau (or pCVR for the standard bidder)."""
    cpm = np.asarray(signal, float) * np.asarray(V, float) / b["exposure_divisor"] * 1000.0 * lam
    return np.clip(cpm, 0.0, b["max_cpm"])


def quadrant_aware_bids(mu0, tau_cal, V, clearing, lam, b):
    q = classify(mu0, tau_cal, b)
    eiv = np.maximum(tau_cal, 0) * V
    rec = np.clip(value_cpm_from(tau_cal, V, lam, b), b["min_cpm"], b["max_cpm"])
    bid = shade_bid(np.where(q == PERSUADABLE, rec, 0.0), clearing, b)
    bid = np.where(q == SURE_THING, b["sure_thing_floor_cpm"], bid)
    rec = np.where(q == PERSUADABLE, rec, 0.0)
    return {"quadrant": q, "eiv": np.where(q == PERSUADABLE, eiv, 0.0), "recommended_cpm": rec, "shaded_cpm": bid}


def standard_pcvr_bids(pcvr, V, clearing, lam, b):
    rec = value_cpm_from(pcvr, V, lam, b)
    return shade_bid(rec, clearing, b)


def raw_uplift_bids(tau_raw, V, clearing, lam, b):
    rec = value_cpm_from(np.maximum(tau_raw, 0), V, lam, b)
    return shade_bid(rec, clearing, b)


class PacingController:
    """PID controller producing a bid multiplier lambda from budget-delivery error."""

    def __init__(self, kp=0.5, ki=0.05, kd=0.0, lambda_min=0.2, lambda_max=2.0):
        self.kp, self.ki, self.kd, self.lo, self.hi = kp, ki, kd, lambda_min, lambda_max
        self.integral = 0.0
        self.prev_err = 0.0
        self.lam = 1.0

    def update(self, spent, total_budget, elapsed_frac):
        """Positive error = under-delivering -> raise lambda."""
        err = (elapsed_frac * total_budget - spent) / max(total_budget, 1e-9)
        self.integral = float(np.clip(self.integral + err, -20, 20))
        d = err - self.prev_err
        self.prev_err = err
        self.lam = float(np.clip(1.0 + self.kp * err * 10 + self.ki * self.integral + self.kd * d, self.lo, self.hi))
        return self.lam


class UpliftBiddingEngine:
    def __init__(self, cfg=None, models_dir=None, seed=None):
        self.cfg = cfg or load_config()
        self.b = {**self.cfg["bidding"]}
        self.models_dir = Path(models_dir) if models_dir else out_dir(self.cfg, "models")
        self.rng = np.random.default_rng(seed if seed is not None else self.cfg["seed"])
        self.pacer = PacingController(**self.cfg["bidding"]["pacing"])
        self.budget_total, self.spent, self.n_bids = 1000.0, 0.0, 0
        self._load()

    def _load(self):
        reg = json.loads((self.models_dir / "model_registry.json").read_text(encoding="utf-8"))
        self.registry = reg
        self.serving_model = reg["serving_model"]
        self.features = reg["features"]
        self.calibrator = joblib.load(self.models_dir / reg["calibrators"][self.serving_model])
        base = joblib.load(self.models_dir / "baseline_organic_pcvr.joblib")
        for m in (base.organic, base.pcvr):  # single-row inference is faster on CPU
            m.get_booster().set_param({"device": "cpu"})
        self.baseline = base
        if self.serving_model == "dragonnet":
            from ..models.neural_uplift import DragonNetCUDA
            self.model = DragonNetCUDA.load(self.models_dir / "dragonnet_cuda.pt", self.cfg)
        else:
            self.model = joblib.load(self.models_dir / reg["models"][self.serving_model]["main_file"])
            fin = getattr(self.model, "final", None)
            if fin is not None:
                fin.get_booster().set_param({"device": "cpu"})
        self.loaded_models = list(reg["models"].keys())

    def _frame(self, rows):
        import pandas as pd
        recs = [{f: r.get(f, DEFAULTS[f]) for f in self.features} for r in rows]
        return pd.DataFrame(recs, columns=self.features)

    def score_batch(self, rows, lam=None, allow_holdout=True, win_rate=None):
        t0 = time.perf_counter()
        df = self._frame(rows)
        tau_raw = np.asarray(self.model.predict_tau(df)).ravel()
        tau_cal = self.calibrator.transform(tau_raw, win_rate)
        mu0 = self.baseline.predict_organic(df)
        lam = self.pacer.lam if lam is None else lam
        V = df["predicted_margin_rate"].values * self.b["order_value"]
        out = quadrant_aware_bids(mu0, tau_cal, V, df["market_clearing_cpm"].values, lam, self.b)
        q = out["quadrant"]
        decisions = np.where(q == PERSUADABLE, "BID", np.where(q == SURE_THING, "SUPPRESS_SURE_THING",
                             np.where(q == SLEEPING_DOG, "BLOCK_SLEEPING_DOG", "NO_BID")))
        ghost = np.zeros(len(df), bool)
        if allow_holdout and self.b["ghost_epsilon"] > 0:
            ghost = (decisions == "BID") & (self.rng.random(len(df)) < self.b["ghost_epsilon"])
            decisions = np.where(ghost, "GHOST_HOLDOUT", decisions)
        shaded = np.where(ghost, 0.0, out["shaded_cpm"])
        lat = (time.perf_counter() - t0) * 1000.0 / max(len(df), 1)
        results = []
        for i in range(len(df)):
            r = {"request_id": str(uuid.uuid4()), "decision": str(decisions[i]), "quadrant": str(QUAD_CODES[q[i]]),
                 "p0_organic": float(mu0[i]), "tau_raw": float(tau_raw[i]), "tau_calibrated": float(tau_cal[i]),
                 "expected_incremental_value": float(out["eiv"][i]),
                 "recommended_cpm_bid": float(out["recommended_cpm"][i]), "shaded_cpm_bid": float(shaded[i]),
                 "is_ghost_holdout": bool(ghost[i]), "pacing_lambda": float(lam), "latency_ms": float(lat),
                 "alert": "NEGATIVE_LIFT" if q[i] == SLEEPING_DOG else None}
            results.append(r)
        return results

    def score(self, row, **kw):
        t0 = time.perf_counter()
        r = self.score_batch([row], **kw)[0]
        r["latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return r

    def record_spend(self, shaded_cpm):
        self.spent += shaded_cpm / 1000.0
        self.n_bids += 1

    def pace(self, elapsed_frac):
        return self.pacer.update(self.spent, self.budget_total, elapsed_frac)
