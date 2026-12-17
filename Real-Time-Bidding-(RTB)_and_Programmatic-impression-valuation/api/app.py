"""Flask REST API for RTB impression valuation + first-price bid shading (Swagger UI at /apidocs)."""
from __future__ import annotations
import sys
import time
from pathlib import Path
from typing import Any

from flasgger import Swagger
from flask import Flask, jsonify, request
from flask_cors import CORS
from jsonschema import Draft7Validator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.inference.rtb_engine import DEFAULT_REQUEST, PERSONAS, RTBEngine  # noqa: E402
from src.utils.io_utils import load_config, load_json, out_dir  # noqa: E402
from src.utils.logger import JsonlLogger, get_logger  # noqa: E402

NUM = {"type": "number"}
REQUEST_SCHEMA = {
    "type": "object",
    "properties": {
        "user_recency_hours": {"type": "number", "minimum": 0}, "site_search_count": {"type": "integer", "minimum": 0},
        "searched_destination": {"type": "string"}, "nights_count": {"type": "integer", "minimum": 1, "maximum": 60},
        "days_to_checkin": {"type": "integer", "minimum": 0, "maximum": 730}, "loyalty_tier": {"type": "string"},
        "historical_booking_value": {"type": "number", "minimum": 0}, "exchange": {"type": "string"},
        "publisher_domain": {"type": "string"}, "ad_slot_size": {"type": "string"}, "device_os": {"type": "string"},
        "geo_region": {"type": "string"}, "hour_of_day": {"type": "integer", "minimum": 0, "maximum": 23},
        "is_weekend": {"type": "integer", "minimum": 0, "maximum": 1}, "creative_type": {"type": "string"},
        "discount_pct": {"type": "number", "minimum": 0, "maximum": 100},
    },
}
KNOBS = {
    "target_roas": {"type": "number", "exclusiveMinimum": 0, "maximum": 100},
    "reserve_floor_cpm": {"type": "number", "minimum": 0}, "max_cpm_cap": {"type": "number", "exclusiveMinimum": 0},
    "alpha": {"type": "number", "minimum": 0, "maximum": 1}, "pacing_multiplier": {"type": "number", "minimum": 0, "maximum": 1},
}
BID_SCHEMA = Draft7Validator({"type": "object", "required": ["bid_request"], "properties": {"bid_request": REQUEST_SCHEMA, **KNOBS}})
BATCH_SCHEMA_BASE = {"type": "object", "required": ["requests"],
                     "properties": {"requests": {"type": "array", "minItems": 1, "items": REQUEST_SCHEMA}, **KNOBS}}
SIM_SCHEMA = Draft7Validator({"type": "object", "properties": {"n_impressions": {"type": "integer", "minimum": 100, "maximum": 50000},
                                                              "seed": {"type": "integer"}, **KNOBS}})


def _errors(v: Draft7Validator, body: Any) -> list[str]:
    if not isinstance(body, dict):
        return ["body must be a JSON object"]
    return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in v.iter_errors(body)][:10]


def create_app(warmup: bool = True) -> Flask:
    cfg = load_config()
    app = Flask(__name__)
    CORS(app)
    app.config["SWAGGER"] = {"title": "RTB Impression Valuation API", "uiversion": 3, "auth": "null"}  # "null": flasgger renders None (JS error) otherwise
    Swagger(app, template={"info": {
        "title": "RTB & Programmatic Impression Valuation API", "version": "1.0.0",
        "description": "DCNv2+ESMM valuation and censored-survival first-price bid shading on GPU."}})
    log = get_logger("api", "api.log")
    tele = JsonlLogger("api_telemetry.jsonl")
    engine = RTBEngine.get()
    if warmup:
        engine.warmup()
        log.info("engine warmed up on %s", engine.device)
    max_batch = cfg["api"]["max_batch"]

    def knobs(b: dict[str, Any]) -> dict[str, Any]:
        return {"target_roas": b.get("target_roas"), "reserve_floor": b.get("reserve_floor_cpm"),
                "max_cpm_cap": b.get("max_cpm_cap"), "alpha": b.get("alpha"), "pacing_multiplier": b.get("pacing_multiplier", 1.0)}

    def bad(msgs: list[str]):
        return jsonify({"error": "validation_error", "details": msgs}), 400

    @app.before_request
    def _t0() -> None:
        request._t0 = time.perf_counter()  # type: ignore[attr-defined]

    @app.after_request
    def _telemetry(resp):
        if request.path.startswith("/api/v1"):
            tele.write(path=request.path, status=resp.status_code,
                       wall_ms=(time.perf_counter() - getattr(request, "_t0", time.perf_counter())) * 1000)
        return resp

    @app.get("/health")
    def health():
        """Service health, GPU telemetry and loaded model versions.
        ---
        tags: [Ops]
        responses:
          200:
            description: Service status, CUDA availability, device, VRAM usage and model versions
        """
        return jsonify(engine.health())

    @app.get("/api/v1/personas")
    def personas():
        """Pre-loaded demo personas (bid requests).
        ---
        tags: [Bidding]
        responses:
          200:
            description: Map of persona name to bid request
        """
        return jsonify(PERSONAS)

    @app.post("/api/v1/predict")
    def predict():
        """Stage-1 valuation only: pCTR, pCVR, pCTCVR, booking value, expected value CPM.
        ---
        tags: [Bidding]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              properties:
                bid_request: {type: object}
                target_roas: {type: number, example: 4.0}
        responses:
          200: {description: Valuation outputs}
          400: {description: Validation error}
        """
        body = request.get_json(silent=True)
        errs = _errors(BID_SCHEMA, body)
        if errs:
            return bad(errs)
        r = engine.score([body["bid_request"]], **knobs(body))
        o = engine.format_single(r)
        return jsonify({k: o[k] for k in ("pctr", "pcvr", "pctcvr", "predicted_booking_value", "unshaded_cpm")}
                       | {"latency_breakdown_ms": o["latency_breakdown_ms"]})

    @app.post("/api/v1/bid")
    def bid():
        """Value one impression and return the surplus-optimal shaded first-price bid.
        ---
        tags: [Bidding]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [bid_request]
              properties:
                bid_request:
                  type: object
                  example: {searched_destination: Miami, days_to_checkin: 6, loyalty_tier: Gold, exchange: Magnite, ad_slot_size: native, device_os: iOS, hour_of_day: 20, creative_type: DynamicRate}
                target_roas: {type: number, example: 4.0}
                reserve_floor_cpm: {type: number, example: 0.5}
                max_cpm_cap: {type: number, example: 60}
                alpha: {type: number, example: 1.0, description: shading aggressiveness 0..1}
        responses:
          200: {description: "pctr, pcvr, pctcvr, predicted_booking_value, unshaded_cpm, shaded_bid_cpm, shading_ratio_pct, expected_surplus_cpm, predicted_win_prob, clearing_price_quantiles, latency_breakdown_ms"}
          400: {description: Validation error}
        """
        body = request.get_json(silent=True)
        errs = _errors(BID_SCHEMA, body)
        if errs:
            return bad(errs)
        r = engine.score([body["bid_request"]], **knobs(body))
        out = engine.format_single(r)
        out["target_roas"] = r["target_roas"]
        return jsonify(out)

    @app.post("/api/v1/batch_bid")
    def batch_bid():
        """Vectorized GPU scoring of up to 5,000 impressions per call.
        ---
        tags: [Bidding]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [requests]
              properties:
                requests: {type: array, items: {type: object}}
                target_roas: {type: number}
        responses:
          200: {description: Per-impression bids plus throughput and latency}
          400: {description: Validation error or batch too large}
        """
        body = request.get_json(silent=True)
        schema = {**BATCH_SCHEMA_BASE, "properties": {**BATCH_SCHEMA_BASE["properties"],
                                                       "requests": {**BATCH_SCHEMA_BASE["properties"]["requests"], "maxItems": max_batch}}}
        errs = _errors(Draft7Validator(schema), body)
        if errs:
            return bad(errs)
        r = engine.score(body["requests"], **knobs(body))
        a = r["arrays"]
        lat = {k: round(v, 3) for k, v in r["latency_ms"].items()}
        return jsonify({
            "n": r["n"], "latency_ms": lat, "throughput_imps_per_sec": r["n"] / (lat["total_ms"] / 1000.0),
            "summary": {"mean_unshaded_cpm": float(a["unshaded_cpm"].mean()), "mean_shaded_bid_cpm": float(a["shaded_bid_cpm"].mean()),
                        "mean_win_prob": float(a["predicted_win_prob"].mean()), "no_bid_rate": float(a["no_bid"].mean())},
            "bids": {k: a[k].round(5).tolist() for k in ("pctr", "pcvr", "unshaded_cpm", "shaded_bid_cpm", "predicted_win_prob", "expected_surplus_cpm")}})

    @app.post("/api/v1/simulate_auction")
    def simulate():
        """Counterfactual first-price replay: Static Segment vs Unshaded DCNv2 vs DCNv2 + Bid Shading.
        ---
        tags: [Simulation]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                n_impressions: {type: integer, example: 2000}
                target_roas: {type: number, example: 4.0}
                seed: {type: integer, example: 0}
        responses:
          200: {description: Win rate, spend, gross bookings, realized ROAS, net surplus per strategy}
          400: {description: Validation error}
        """
        body = request.get_json(silent=True) or {}
        errs = _errors(SIM_SCHEMA, body)
        if errs:
            return bad(errs)
        res = engine.simulate_auction(n=body.get("n_impressions", 1000), target_roas=body.get("target_roas"),
                                      reserve_floor=body.get("reserve_floor_cpm"), max_cpm_cap=body.get("max_cpm_cap"),
                                      alpha=body.get("alpha"), seed=body.get("seed", 0))
        return jsonify(res)

    @app.get("/api/v1/metrics")
    def metrics():
        """Offline evaluation metrics and live rolling latency percentiles.
        ---
        tags: [Ops]
        responses:
          200: {description: offline metrics + p50/p95/p99 latencies}
        """
        mdir = out_dir("metrics")
        offline = {}
        for name in ("valuation_metrics", "shading_metrics", "auction_counterfactual_comparison"):
            p = mdir / f"{name}.json"
            if p.exists():
                offline[name] = load_json(p)
        return jsonify({"offline": offline, "live_latency_ms": engine.latency_percentiles(),
                        "requests_served": engine.n_requests, "sla_ms": cfg["sla"]["e2e_ms"], "gpu": engine.health()})

    @app.errorhandler(404)
    def nf(_e):
        return jsonify({"error": "not_found"}), 404

    @app.errorhandler(Exception)
    def err(e):
        log.exception("unhandled")
        return jsonify({"error": "internal_error", "message": str(e)}), 500

    return app


if __name__ == "__main__":
    c = load_config()
    create_app().run(host=c["api"]["host"], port=c["api"]["port"], threaded=True)
