"""Production Flask REST API (Swagger UI at /apidocs) for the uplift bidding engine."""
import json
import time
import uuid
from pathlib import Path
import numpy as np
from flask import Flask, jsonify, request, g
from flasgger import Swagger
from pydantic import BaseModel, Field, ValidationError

from ..utils.config import load_config, out_dir, ROOT
from ..utils.device import vram_info
from ..utils.logger import get_logger, jsonl_append, read_jsonl_tail

cfg = load_config()
log = get_logger("api")
_engine = None
_sim_cache = {}


class BidRequest(BaseModel):
    days_since_last_visit: float = Field(14.0, ge=0)
    cart_abandonment_value: float = Field(0.0, ge=0)
    prior_orders_90d: int = Field(0, ge=0)
    loyalty_tier: int = Field(0, ge=0, le=3)
    is_branded_search_user: int = Field(0, ge=0, le=1)
    organic_pageviews_7d: int = Field(3, ge=0)
    ad_impressions_7d: int = Field(1, ge=0)
    ad_clicks_30d: int = Field(0, ge=0)
    hours_since_last_ad: float = Field(48.0, ge=0)
    device_type: int = Field(0, ge=0, le=2)
    publisher_quality_score: float = Field(0.6, ge=0, le=1)
    hour_of_day: int = Field(12, ge=0, le=23)
    geo_tier: int = Field(2, ge=1, le=3)
    market_clearing_cpm: float = Field(5.0, gt=0)
    predicted_margin_rate: float = Field(0.3, gt=0, le=1)
    pacing_lambda: float | None = Field(None, gt=0, le=10)
    allow_holdout: bool = True
    win_rate: float | None = Field(None, gt=0, le=1)

    def features(self):
        d = self.model_dump()
        for k in ("pacing_lambda", "allow_holdout", "win_rate"):
            d.pop(k)
        return d


def get_engine():
    global _engine
    if _engine is None:
        from ..bidding.uplift_bidder import UpliftBiddingEngine
        _engine = UpliftBiddingEngine(cfg)
        _engine.score({}, allow_holdout=False)  # warm-up (CUDA context / kernels)
    return _engine


def reset_engine():
    global _engine
    _engine = None
    _sim_cache.clear()


def create_app():
    app = Flask(__name__)
    app.config["SWAGGER"] = {"title": "Uplift Bidding Engine API", "uiversion": 3}
    Swagger(app, template={"info": {"title": "Incrementality-Driven Uplift Bidding API", "version": "1.0",
                                    "description": "Bid on CATE τ(x): suppress Sure Things, block Sleeping Dogs, bid on Persuadables."}})

    @app.before_request
    def _start():
        g.t0 = time.perf_counter()
        g.rid = str(uuid.uuid4())

    def _log(decision_rec, endpoint):
        jsonl_append("api_requests.jsonl", {"endpoint": endpoint, **decision_rec}, out_dir(cfg, "logs"))

    def _bad(msg, code=400):
        return jsonify({"error": msg, "request_id": g.rid}), code

    @app.get("/health")
    def health():
        """Service health, GPU telemetry, loaded models, artifact status.
        ---
        tags: [Health]
        responses:
          200: {description: Service status}
        """
        md = out_dir(cfg, "models")
        reg_path = md / "model_registry.json"
        models, serving, ready = [], None, False
        if reg_path.exists():
            reg = json.loads(reg_path.read_text(encoding="utf-8"))
            models, serving = list(reg["models"].keys()), reg["serving_model"]
            ready = True
        arts = {k: sorted(p.name for p in out_dir(cfg, k).iterdir() if p.name != ".gitkeep")
                for k in ("data", "models", "viz", "plots", "metrics", "screenshots")}
        import torch
        return jsonify({"status": "ok" if ready else "degraded", "models_ready": ready,
                        "cuda_available": torch.cuda.is_available(), "gpu": vram_info(),
                        "models_loaded": models, "serving_model": serving,
                        "artifacts": {k: len(v) for k, v in arts.items()}, "artifact_files": arts})

    @app.post("/api/v1/bid")
    def bid():
        """Single real-time bid valuation.
        ---
        tags: [Bidding]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                days_since_last_visit: {type: number, example: 21}
                cart_abandonment_value: {type: number, example: 45}
                prior_orders_90d: {type: integer, example: 1}
                loyalty_tier: {type: integer, example: 1}
                is_branded_search_user: {type: integer, example: 0}
                organic_pageviews_7d: {type: integer, example: 6}
                ad_impressions_7d: {type: integer, example: 2}
                ad_clicks_30d: {type: integer, example: 0}
                hours_since_last_ad: {type: number, example: 48}
                device_type: {type: integer, example: 0}
                publisher_quality_score: {type: number, example: 0.7}
                hour_of_day: {type: integer, example: 20}
                geo_tier: {type: integer, example: 2}
                market_clearing_cpm: {type: number, example: 5}
                predicted_margin_rate: {type: number, example: 0.35}
                allow_holdout: {type: boolean, example: false}
        responses:
          200: {description: "decision, quadrant, p0_organic, tau_raw, tau_calibrated, expected_incremental_value, recommended_cpm_bid, shaded_cpm_bid, latency_ms"}
          400: {description: Validation error}
          503: {description: Models not trained}
        """
        try:
            req = BidRequest(**(request.get_json(silent=True) or {}))
        except ValidationError as e:
            return _bad(json.loads(e.json())[0]["loc"][0] + ": " + json.loads(e.json())[0]["msg"])
        try:
            eng = get_engine()
        except FileNotFoundError:
            return _bad("models not trained; run python run_pipeline.py", 503)
        res = eng.score(req.features(), lam=req.pacing_lambda, allow_holdout=req.allow_holdout, win_rate=req.win_rate)
        res["request_id"] = g.rid
        res["latency_ms"] = round((time.perf_counter() - g.t0) * 1000, 3)
        _log({k: res[k] for k in ("request_id", "quadrant", "p0_organic", "tau_calibrated", "shaded_cpm_bid",
                                  "decision", "latency_ms")}, "/api/v1/bid")
        return jsonify(res)

    @app.post("/api/v1/bid/batch")
    def bid_batch():
        """Batch auction scoring.
        ---
        tags: [Bidding]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                requests: {type: array, items: {type: object}}
                allow_holdout: {type: boolean}
        responses:
          200: {description: List of decisions plus quadrant counts}
        """
        body = request.get_json(silent=True) or {}
        rows = body.get("requests")
        if not isinstance(rows, list) or not rows:
            return _bad("'requests' must be a non-empty list")
        if len(rows) > 5000:
            return _bad("max 5000 requests per batch")
        try:
            reqs = [BidRequest(**r) for r in rows]
        except (ValidationError, TypeError) as e:
            return _bad(f"invalid request item: {str(e)[:200]}")
        try:
            eng = get_engine()
        except FileNotFoundError:
            return _bad("models not trained; run python run_pipeline.py", 503)
        out = eng.score_batch([r.features() for r in reqs], allow_holdout=bool(body.get("allow_holdout", True)))
        lat = round((time.perf_counter() - g.t0) * 1000, 3)
        counts = {}
        for r in out:
            counts[r["decision"]] = counts.get(r["decision"], 0) + 1
            _log({k: r[k] for k in ("request_id", "quadrant", "p0_organic", "tau_calibrated", "shaded_cpm_bid", "decision")}
                 | {"latency_ms": r["latency_ms"]}, "/api/v1/bid/batch")
        return jsonify({"request_id": g.rid, "n": len(out), "decision_counts": counts, "latency_ms": lat, "results": out})

    @app.post("/api/v1/simulate")
    def simulate():
        """Counterfactual budget simulation: Standard pCVR vs Raw Uplift vs Quadrant-Aware Uplift.
        ---
        tags: [Simulation]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                budget: {type: number, example: 10000}
                sure_thing_threshold: {type: number, example: 0.25}
        responses:
          200: {description: Policy comparison}
        """
        body = request.get_json(silent=True) or {}
        try:
            budget = float(body.get("budget", 10000))
            thr = body.get("sure_thing_threshold")
            thr = None if thr is None else float(thr)
        except (TypeError, ValueError):
            return _bad("budget / sure_thing_threshold must be numeric")
        if not 100 <= budget <= 1_000_000:
            return _bad("budget must be within [100, 1000000]")
        try:
            eng = get_engine()
        except FileNotFoundError:
            return _bad("models not trained; run python run_pipeline.py", 503)
        from ..evaluation import run_eval, uplift_metrics as um
        from ..data.ghost_ad_generator import load_splits
        if "scored" not in _sim_cache:
            te = load_splits(cfg)["test"]
            models = {eng.serving_model: eng.model}
            md = out_dir(cfg, "models")
            taus, tcal, pcvr, mu0 = run_eval.score_frame(models, eng.registry, md, te)
            _sim_cache["scored"] = (te, pcvr, taus[eng.serving_model], tcal[eng.serving_model], mu0)
        te, pcvr, tr, tc, mu0 = _sim_cache["scored"]
        rep = um.simulate_policies(te, pcvr, tr, tc, mu0, budget, cfg["bidding"], thr)
        rep["request_id"] = g.rid
        _log({"request_id": g.rid, "decision": "SIMULATE", "latency_ms": round((time.perf_counter() - g.t0) * 1000, 3)}, "/api/v1/simulate")
        return jsonify(rep)

    @app.get("/api/v1/metrics")
    def metrics():
        """Serve JSON/CSV reports from output/metrics/.
        ---
        tags: [Metrics]
        parameters:
          - {in: query, name: name, type: string, description: "optional report name, e.g. model_comparison"}
        responses:
          200: {description: Reports}
          404: {description: Not found}
        """
        md = out_dir(cfg, "metrics")
        name = request.args.get("name")
        if name:
            p = md / f"{Path(name).stem}.json"
            if not p.exists():
                return _bad(f"report '{name}' not found", 404)
            return jsonify(json.loads(p.read_text(encoding="utf-8")))
        out = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(md.glob("*.json"))}
        csv = md / "decile_calibration_table.csv"
        if csv.exists():
            import pandas as pd
            out["decile_calibration_table"] = pd.read_csv(csv).to_dict(orient="records")
        return jsonify(out)

    @app.get("/api/v1/flows")
    def flows():
        """End-to-end flow report: 5 flows x 2 examples with per-stage, per-flow and overall metrics.
        ---
        tags: [Metrics]
        parameters:
          - {in: query, name: flow, type: string, description: "optional flow id A-E"}
        responses:
          200: {description: Flow report}
          404: {description: Not generated}
        """
        p = out_dir(cfg, "metrics") / "flow_report.json"
        if not p.exists():
            return _bad("flow_report.json not found; run python run_pipeline.py --stage evaluate", 404)
        rep = json.loads(p.read_text(encoding="utf-8"))
        fid = request.args.get("flow")
        if fid:
            sel = [f for f in rep["flows"] if f["id"] == fid.upper()]
            if not sel:
                return _bad(f"unknown flow '{fid}'", 404)
            return jsonify({"flow": sel[0], "overall": rep["overall"]})
        return jsonify(rep)

    @app.get("/api/v1/logs")
    def logs():
        """Recent API request log entries.
        ---
        tags: [Metrics]
        parameters:
          - {in: query, name: n, type: integer, default: 20}
        responses:
          200: {description: Log tail}
        """
        n = min(int(request.args.get("n", 20)), 200)
        return jsonify(read_jsonl_tail("api_requests.jsonl", n, out_dir(cfg, "logs")))

    return app


app = create_app()

if __name__ == "__main__":
    try:
        get_engine()
        log.info("Bidding engine loaded")
    except FileNotFoundError:
        log.warning("No trained models found; run python run_pipeline.py")
    app.run(host=cfg["api"]["host"], port=cfg["api"]["port"], debug=False, threaded=True)
