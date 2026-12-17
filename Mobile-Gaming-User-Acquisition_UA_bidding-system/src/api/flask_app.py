"""Flask REST API: real-time UA bid valuation, auction simulation, calibration. Swagger UI at /apidocs/."""
from __future__ import annotations

import collections
import threading
import time
from typing import Literal

import numpy as np
from flasgger import Swagger
from flask import Flask, jsonify, redirect, request
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ..data.synthetic_generator import CONNS, FORMATS, GENRES, OSES, TIERS
from ..pipeline.inference import OUT_KEYS, UAEngine
from ..utils.device import gpu_info, latency_percentiles, load_config, load_json, out_dir
from ..utils.logger import LOG_DIR, append_jsonl, get_logger

log = get_logger("ua.api", "api.log")

Genre = Literal["Hyper-Casual", "Puzzle", "RPG", "4X Strategy", "Casino"]
AdFormat = Literal["Playable", "Rewarded Video", "Interstitial"]
Tier = Literal["Flagship GPU", "Mid-Range", "Budget"]
Conn = Literal["Wi-Fi", "5G", "4G"]


class Impression(BaseModel):
    model_config = ConfigDict(extra="ignore")
    imp_id: str | None = None
    publisher_bundle_id: str = "com.studio0001"
    publisher_genre: Genre = "4X Strategy"
    ad_format: AdFormat = "Playable"
    creative_id: str = "cr_001"
    device_tier: Tier = "Flagship GPU"
    os: Literal["iOS", "Android"] = "iOS"
    skan_privacy_flag: int = Field(0, ge=0, le=1)
    connection_type: Conn = "Wi-Fi"
    hour_of_day: int = Field(20, ge=0, le=23)
    country_tier: int = Field(1, ge=1, le=3)
    floor_price_ecpm: float = Field(5.0, ge=0.0, le=5000.0)


class BidRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    impression: Impression | None = None
    impressions: list[Impression] | None = Field(None, max_length=512)
    target_roas: float = Field(1.5, gt=0.05, le=20.0)
    pacing_lambda: float = Field(1.0, ge=0.0, le=3.0)
    include_surplus_curve: bool = False

    @model_validator(mode="after")
    def _one_of(self):
        if (self.impression is None) == (self.impressions is None):
            raise ValueError("provide exactly one of 'impression' or 'impressions'")
        return self


class SimRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    n_impressions: int = Field(20000, ge=1000, le=60000)
    target_roas: float = Field(1.5, gt=0.05, le=20.0)
    budget_fraction: float = Field(0.15, gt=0.02, le=3.0)
    seed: int = 0
    apply_live_calibration: bool = True


class Cohort(BaseModel):
    hour: int = Field(0, ge=0, le=23)
    impressions: int = Field(..., gt=0)
    installs: float = Field(..., ge=0)
    predicted_installs: float = Field(..., gt=0)
    revenue_d7: float = Field(0.0, ge=0)
    predicted_revenue_d7: float = Field(0.0, ge=0)


class SimulatedDrift(BaseModel):
    n_cohorts: int = Field(6, ge=1, le=24)
    cohort_size: int = Field(4000, ge=500, le=20000)
    drift_pipm: float = Field(1.0, gt=0.2, le=5)
    drift_ltv: float = Field(1.0, gt=0.2, le=5)
    seed: int = 0


class CalibrateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    cohorts: list[Cohort] | None = None
    simulate: SimulatedDrift | None = None
    reset: bool = False


SWAGGER_TEMPLATE = {
    "swagger": "2.0",
    "info": {"title": "Mobile Gaming UA Bidding API", "version": "1.0.0",
             "description": "GPU pIPM x pLTV valuation with censored first-price bid shading, PID pacing and live MMP calibration."},
    "tags": [{"name": "system"}, {"name": "bidding"}, {"name": "simulation"}, {"name": "calibration"}],
}

IMPRESSION_EXAMPLE = {"publisher_bundle_id": "com.studio0042", "publisher_genre": "4X Strategy", "ad_format": "Playable", "creative_id": "cr_017",
                      "device_tier": "Flagship GPU", "os": "iOS", "skan_privacy_flag": 1, "connection_type": "Wi-Fi", "hour_of_day": 21,
                      "country_tier": 1, "floor_price_ecpm": 6.0}


def _fmt(r: dict, i: int, imp_id: str | None, lat_ms: float) -> dict:
    f = lambda k: float(r[k][i])
    return {"imp_id": imp_id, "pCTR": f("pctr"), "pCTI": f("pcti"), "pIPM": f("pipm"), "pPay": f("p_pay"),
            "pLTV_D7": f("pltv7"), "pLTV_D30": f("pltv30"), "whale_score": f("whale_score"),
            "expected_value_ecpm": f("ev"), "optimal_shaded_bid_ecpm": f("bid"), "unpaced_shaded_bid_ecpm": f("shaded_bid_unpaced"),
            "win_probability": f("win_prob"), "expected_surplus_ecpm": f("exp_surplus"),
            "bid_decision": "BID" if f("bid_ok") > 0.5 else "NO_BID", "inference_latency_ms": lat_ms}


def create_app(engine: UAEngine | None = None) -> Flask:
    cfg = load_config()
    app = Flask(__name__)
    app.json.sort_keys = False
    Swagger(app, template=SWAGGER_TEMPLATE, config={"headers": [], "specs": [{"endpoint": "apispec", "route": "/apispec.json", "rule_filter": lambda r: True, "model_filter": lambda t: True}],
                                                    "static_url_path": "/flasgger_static", "swagger_ui": True, "auth": "{}", "specs_route": "/apidocs/"})
    eng = engine or UAEngine(cfg)
    t_start = time.time()
    lat_buf: collections.deque = collections.deque(maxlen=5000)
    counters = collections.Counter()
    sla = cfg["api"]["latency_sla_ms"]
    state_lock = threading.Lock()

    def err(msg, code=400, details=None):
        return jsonify({"error": msg, "details": details}), code

    @app.errorhandler(ValidationError)
    def _val(e: ValidationError):
        return err("validation error", 422, [{"loc": list(x["loc"]), "msg": x["msg"]} for x in e.errors()])

    @app.errorhandler(Exception)
    def _any(e):
        if hasattr(e, "code") and isinstance(e.code, int) and e.code < 500:
            return err(getattr(e, "name", "error"), e.code)
        log.exception("unhandled error")
        return err("internal error", 500, str(e))

    @app.get("/")
    def root():
        return redirect("/apidocs/")

    @app.get("/health")
    def health():
        """Service health: CUDA status, device, VRAM, model versions and calibration state.
        ---
        tags: [system]
        responses:
          200:
            description: Health payload
        """
        g = gpu_info()
        meta = eng.meta
        return jsonify({"status": "ok", "uptime_s": round(time.time() - t_start, 1), "cuda_available": g["cuda_available"],
                        "device": g.get("device"), "device_in_use": str(eng.device),
                        "vram": {k: g.get(k) for k in ("total_vram_mb", "used_vram_mb", "free_vram_mb", "allocated_mb")},
                        "torch": g.get("torch"), "cuda_runtime": g.get("cuda_runtime"),
                        "precision": "fp16 autocast" if eng.amp else "fp32", "cuda_graph_serving": eng.graph_enabled,
                        "models": {"student": meta["model_version"], "shader": meta["shader_version"], "n_params": meta["n_params"], "trained_at": meta["trained_at"]},
                        "calibration": {**eng.mult.state(), "pipm_isotonic": meta["calibration"]["pipm"], "pay_platt": meta["calibration"]["pay30"],
                                        "ltv_power": meta["calibration"].get("ltv30")},
                        "latency_sla_ms": sla, "requests_served": dict(counters)})

    @app.get("/v1/options")
    def options():
        """Valid categorical values for building bid requests.
        ---
        tags: [system]
        responses:
          200:
            description: Enumerations
        """
        return jsonify({"publisher_genre": GENRES, "ad_format": FORMATS, "device_tier": TIERS, "os": OSES, "connection_type": CONNS,
                        "country_tier": [1, 2, 3], "example_impression": IMPRESSION_EXAMPLE})

    @app.post("/v1/bid")
    def bid():
        """Real-time OpenRTB-style bid valuation (single or batch).
        ---
        tags: [bidding]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              properties:
                impression:
                  type: object
                  example: {"publisher_bundle_id": "com.studio0042", "publisher_genre": "4X Strategy", "ad_format": "Playable", "creative_id": "cr_017", "device_tier": "Flagship GPU", "os": "iOS", "skan_privacy_flag": 1, "connection_type": "Wi-Fi", "hour_of_day": 21, "country_tier": 1, "floor_price_ecpm": 6.0}
                impressions:
                  type: array
                  items: {type: object}
                target_roas: {type: number, example: 1.5}
                pacing_lambda: {type: number, example: 1.0}
                include_surplus_curve: {type: boolean, example: false}
        responses:
          200:
            description: pCTR, pCTI, pIPM, pPay, pLTV D7/D30, E[V] eCPM, shaded bid, win probability, surplus, BID/NO_BID, latency
          422:
            description: Validation error
        """
        t0 = time.perf_counter()
        req = BidRequest.model_validate(request.get_json(force=True, silent=False))
        imps = [req.impression] if req.impression is not None else req.impressions
        recs = [i.model_dump() for i in imps]
        t1 = time.perf_counter()
        curve = None
        if req.include_surplus_curve and len(recs) == 1:
            rt = eng.valuate_records(recs, req.target_roas, req.pacing_lambda, return_curve=True)
            r = {k: rt[k].float().cpu().numpy() for k in OUT_KEYS}
            curve = {"bid_grid_ecpm": rt["grid"][0].cpu().tolist(), "win_probability": rt["cdf"][0].cpu().tolist(),
                     "surplus_ecpm": rt["surplus_curve"][0].cpu().tolist(), "clearing_mu": float(rt["clr_mu"][0]), "clearing_sigma": float(rt["clr_sigma"][0])}
        else:
            r = eng.valuate_records(recs, req.target_roas, req.pacing_lambda)
        lat = (time.perf_counter() - t1) * 1000.0
        items = [_fmt(r, i, imps[i].imp_id, lat if len(recs) == 1 else lat / len(recs)) for i in range(len(recs))]
        total = (time.perf_counter() - t0) * 1000.0
        lat_buf.append(lat)
        counters["bid"] += 1
        counters["bid_impressions"] += len(recs)
        if lat > sla:
            counters["sla_violations"] += 1
        append_jsonl(LOG_DIR / "api_telemetry.jsonl", {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "route": "/v1/bid", "n": len(recs), "inference_ms": round(lat, 3), "total_ms": round(total, 3)})
        body = {"results": items, "batch_size": len(items), "target_roas": req.target_roas, "pacing_lambda": req.pacing_lambda,
                "live_multipliers": eng.mult.state(), "batch_inference_latency_ms": lat, "server_latency_ms": total}
        if curve is not None:
            body["surplus_curve"] = curve
        if req.impression is not None:
            body.update(items[0])
        return jsonify(body)

    @app.post("/v1/trace")
    def trace():
        """Stage-by-stage trace of one impression: student heads, calibration, E[V], shading, pacing.
        ---
        tags: [bidding]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              properties:
                impression: {type: object}
                target_roas: {type: number, example: 1.5}
                pacing_lambda: {type: number, example: 1.0}
        responses:
          200:
            description: per-stage values
        """
        req = BidRequest.model_validate(request.get_json(force=True))
        if req.impression is None:
            return err("'impression' is required", 422)
        return jsonify(eng.trace(req.impression.model_dump(), req.target_roas, req.pacing_lambda))

    @app.post("/v1/simulate_auction")
    def simulate_auction():
        """GPU auction benchmark: Naive CPI vs Unshaded pIPMxpLTV vs Censored Bid Shading (+PID pacing) on held-out impressions.
        ---
        tags: [simulation]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                n_impressions: {type: integer, example: 20000}
                target_roas: {type: number, example: 1.5}
                budget_fraction: {type: number, example: 0.15}
                seed: {type: integer, example: 0}
        responses:
          200:
            description: Net profit, actual D30 ROAS, whale capture rate, win rate, trajectories
        """
        req = SimRequest.model_validate(request.get_json(silent=True) or {})
        t0 = time.perf_counter()
        out = eng.simulate(req.n_impressions, req.target_roas, req.budget_fraction, req.seed, req.apply_live_calibration)
        out["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
        counters["simulate"] += 1
        return jsonify(out)

    @app.post("/v1/calibrate")
    def calibrate():
        """Update live calibration multipliers from hourly MMP postback cohorts (or simulate drifted cohorts).
        ---
        tags: [calibration]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                cohorts:
                  type: array
                  items:
                    type: object
                    properties:
                      hour: {type: integer}
                      impressions: {type: integer}
                      installs: {type: number}
                      predicted_installs: {type: number}
                      revenue_d7: {type: number}
                      predicted_revenue_d7: {type: number}
                simulate:
                  type: object
                  example: {"n_cohorts": 6, "drift_pipm": 1.25, "drift_ltv": 0.85}
                reset: {type: boolean}
        responses:
          200:
            description: Multipliers before / after and per-cohort ratios
        """
        req = CalibrateRequest.model_validate(request.get_json(silent=True) or {})
        with state_lock:
            before = eng.mult.state()
            if req.reset:
                eng.mult.reset()
                return jsonify({"before": before, "after": eng.mult.state(), "cohorts": []})
            cohorts: list[dict] = []
            if req.cohorts:
                cohorts = [c.model_dump() for c in req.cohorts]
            elif req.simulate:
                s = req.simulate
                df = eng.test_frame()
                rng = np.random.default_rng(s.seed)
                for h in range(s.n_cohorts):
                    sub = df.sample(n=min(s.cohort_size, len(df)), random_state=int(rng.integers(1e9)))
                    v = eng.valuate_df(sub, apply_live=True)
                    pipm = v["pipm"].cpu().numpy()
                    pr7 = float((pipm * v["pltv7"].cpu().numpy()).sum())
                    inst = float(sub.installed.sum()) * s.drift_pipm
                    rev7 = float((sub.installed * sub.ltv_d7).sum()) * s.drift_pipm * s.drift_ltv
                    cohorts.append({"hour": h, "impressions": int(len(sub)), "installs": inst, "predicted_installs": float(pipm.sum()),
                                    "revenue_d7": rev7, "predicted_revenue_d7": pr7})
            else:
                return err("provide 'cohorts', 'simulate' or 'reset'", 400)
            rows = []
            for c in cohorts:
                r_pipm = c["installs"] / max(c["predicted_installs"], 1e-9)
                r_ltv = None
                if c["installs"] > 0 and c["predicted_revenue_d7"] > 0:
                    r_ltv = (c["revenue_d7"] / c["installs"]) / (c["predicted_revenue_d7"] / c["predicted_installs"])
                    r_ltv = float(np.clip(r_ltv, 0.5, 2.0))
                r_pipm = float(np.clip(r_pipm, 0.5, 2.0))
                st = eng.mult.update(r_pipm, r_ltv)
                rows.append({**c, "ratio_pipm": r_pipm, "ratio_ltv": r_ltv, "multipliers": {"pipm": st["pipm_multiplier"], "ltv": st["ltv_multiplier"]}})
            counters["calibrate"] += 1
            after = eng.mult.state()
        append_jsonl(LOG_DIR / "api_telemetry.jsonl", {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "route": "/v1/calibrate", "n_cohorts": len(rows), "after": after})
        return jsonify({"before": before, "after": after, "cohorts": rows, "history": eng.mult.history[-50:]})

    @app.get("/v1/latency")
    def latency():
        """Rolling inference-latency statistics for /v1/bid.
        ---
        tags: [system]
        responses:
          200:
            description: p50/p95/p99 and recent samples
        """
        s = list(lat_buf)
        return jsonify({"stats": latency_percentiles(s), "samples_ms": s[-1000:], "sla_ms": sla, "sla_violations": counters["sla_violations"]})

    @app.get("/v1/metrics")
    def metrics():
        """Offline evaluation metrics produced by the training pipeline.
        ---
        tags: [system]
        responses:
          200:
            description: evaluation.json contents
        """
        p = out_dir("metrics") / "evaluation.json"
        return jsonify(load_json(p)) if p.exists() else err("evaluation.json not found", 404)

    return app


def main() -> None:
    cfg = load_config()
    app = create_app()
    log.info("serving on %s:%s", cfg["api"]["host"], cfg["api"]["port"])
    try:
        from waitress import serve         # production WSGI server: HTTP/1.1 keep-alive, thread pool
        serve(app, host=cfg["api"]["host"], port=cfg["api"]["port"], threads=8, backlog=1024, channel_timeout=120, ident="ua-bidder")
    except ImportError:                      # dev-server fallback (no keep-alive)
        app.run(host=cfg["api"]["host"], port=cfg["api"]["port"], threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
