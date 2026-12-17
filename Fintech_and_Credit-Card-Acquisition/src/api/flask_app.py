"""Production-style Flask REST API with Flasgger/Swagger UI (/apidocs) for the Fintech RTB bidder."""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from flasgger import Swagger
from flask import Flask, jsonify, request
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bidding.valuation_engine import FintechBiddingEngine, simulate_auction_replay  # noqa: E402
from src.data.features import DEVICES, LIQUIDITY, OSES, PUBLISHERS, SLOTS, SSPS  # noqa: E402
from src.utils.gpu_utils import load_config, out_dir  # noqa: E402
from src.utils.logger import LOG_DIR, append_jsonl, get_logger  # noqa: E402

log = get_logger("fintech.api", "api.log")

Pub = Literal["Travel_Rewards", "Personal_Finance", "Mainstream_News", "Cash_Advance_Subprime", "Gaming_Casual"]
PUBLISHER_PRIOR = {"Travel_Rewards": .45, "Personal_Finance": .42, "Mainstream_News": .20, "Cash_Advance_Subprime": .03, "Gaming_Casual": .10}


class BidRequest(BaseModel):
    """OpenRTB-style bid request for one credit-card impression. Protected attributes are NOT accepted."""
    request_id: str | None = None
    publisher_category: Pub
    ssp_id: Literal["ssp_alpha", "ssp_beta", "ssp_gamma", "ssp_delta", "ssp_epsilon", "ssp_zeta"] = "ssp_alpha"
    ad_slot_position: Literal["above_fold", "below_fold", "sidebar", "interstitial"] = "above_fold"
    content_credit_intent_score: float = Field(0.5, ge=0, le=1)
    device_tier: Literal["low", "mid", "high"] = "mid"
    os_type: Literal["ios", "android", "windows", "macos"] = "ios"
    hour_of_day: int = Field(20, ge=0, le=23)
    is_weekend: int = Field(0, ge=0, le=1)
    clean_room_match_flag: int = Field(0, ge=0, le=1)
    in_market_travel_propensity: float = Field(0.3, ge=0, le=1)
    estimated_liquidity_bucket: Literal["low", "medium", "high", "prime"] = "medium"
    historical_publisher_approval_index: float | None = Field(None, ge=0, le=1)
    pacing_multiplier: float | None = Field(None, ge=-0.5, le=5, description="Override the PID shadow multiplier lambda_t")
    include_curves: bool = False

    def record(self) -> dict[str, Any]:
        d = self.model_dump(exclude={"pacing_multiplier", "include_curves", "simulate_oe"})
        if d["historical_publisher_approval_index"] is None:
            d["historical_publisher_approval_index"] = PUBLISHER_PRIOR[d["publisher_category"]]
        return d


class TraceRequest(BidRequest):
    simulate_oe: float | None = Field(None, ge=0, le=3, description="What-if observed/expected ratio for the circuit breaker (no state change)")


class BatchRequest(BaseModel):
    requests: list[BidRequest] = Field(min_length=1, max_length=20000)
    pacing_multiplier: float | None = None


class ReplayRequest(BaseModel):
    n_impressions: int = Field(20000, ge=1000, le=100000)
    seed: int = 7
    budget_usd: float | None = Field(None, gt=0)
    budget_fraction: float = Field(0.4, gt=0, le=2)
    use_circuit_breaker: bool = True


class SpikeRequest(BaseModel):
    publisher_category: Pub = "Personal_Finance"
    ssp_id: Literal["ssp_alpha", "ssp_beta", "ssp_gamma", "ssp_delta", "ssp_epsilon", "ssp_zeta"] = "ssp_alpha"
    n_applications: int = Field(300, ge=10, le=2000)


TEMPLATE = {
    "swagger": "2.0",
    "info": {"title": "Fintech RTB Bidding API", "version": "1.0.0",
             "description": "Expected-Approved-Value bidding for credit-card acquisition: pCTR x pCVR x pApproval x E[bounty], "
                            "censored first-price bid shading, PID pacing, OE circuit breaker and ECOA governance."},
    "tags": [{"name": "serving"}, {"name": "simulation"}, {"name": "governance"}, {"name": "ops"}],
}

BID_EXAMPLE = {"publisher_category": "Travel_Rewards", "ssp_id": "ssp_alpha", "ad_slot_position": "above_fold",
               "content_credit_intent_score": 0.72, "device_tier": "high", "os_type": "ios", "hour_of_day": 20,
               "clean_room_match_flag": 1, "in_market_travel_propensity": 0.65, "estimated_liquidity_bucket": "high"}


def create_app(engine: FintechBiddingEngine | None = None, warm: bool = True) -> Flask:
    cfg = load_config()
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    Swagger(app, template=TEMPLATE, config={"headers": [], "specs": [{"endpoint": "apispec", "route": "/apispec.json",
            "rule_filter": lambda r: True, "model_filter": lambda t: True}], "static_url_path": "/flasgger_static",
            "swagger_ui": True, "specs_route": "/apidocs/"})
    state: dict[str, Any] = {"engine": engine, "test": None, "lock": threading.Lock()}
    if state["engine"] is None:
        try:
            state["engine"] = FintechBiddingEngine.from_artifacts(cfg)
        except Exception as exc:  # models missing -> /health reports it
            log.error("engine load failed: %s", exc)
    if warm and state["engine"] is not None:
        log.info("warm-up latency %.2f ms on %s", state["engine"].warmup(), state["engine"].fast_device)

    def eng() -> FintechBiddingEngine:
        if state["engine"] is None:
            raise RuntimeError("models not loaded: run the training pipeline first")
        return state["engine"]

    def test_df() -> pd.DataFrame:
        if state["test"] is None:
            d = pd.read_parquet(out_dir("data") / "bid_requests.parquet")
            state["test"] = d[d["event_day"] >= cfg["data"]["val_end_day"]].reset_index(drop=True)
        return state["test"]

    @app.errorhandler(ValidationError)
    def _val(e: ValidationError):
        return jsonify({"error": "validation_error", "details": json.loads(e.json())}), 422

    @app.errorhandler(404)
    def _404(e):
        return jsonify({"error": "not_found", "message": str(e)}), 404

    @app.errorhandler(Exception)
    def _err(e: Exception):
        if hasattr(e, "code") and isinstance(e.code, int):  # werkzeug HTTPException
            return jsonify({"error": type(e).__name__, "message": str(e)}), e.code
        log.exception("unhandled")
        return jsonify({"error": "internal_error", "message": str(e)}), 500

    @app.get("/")
    def root():
        return jsonify({"service": "fintech-rtb-bidding", "docs": "/apidocs/", "health": "/health"})

    @app.get("/health")
    def health():
        """Service health, GPU device and warm inference latency.
        ---
        tags: [ops]
        responses:
          200: {description: Health payload (device name, CUDA availability, model load status, warm latency)}
        """
        if state["engine"] is None:
            return jsonify({"status": "degraded", "model_loaded": False, "detail": "artifacts missing"}), 503
        e = eng()
        t0 = time.perf_counter_ns()
        e.bid_records([BidRequest(**BID_EXAMPLE).record()])
        probe = (time.perf_counter_ns() - t0) / 1e6
        h = e.health()
        return jsonify({"status": "ok", "gpu_device_name": h["name"], "cuda_available": h["cuda_available"], "model_loaded": h["model_loaded"],
                        "warm_inference_latency_ms": round(probe, 3), "warmup_median_latency_ms": h["warm_inference_latency_ms"],
                        "sla_ms": cfg["api"]["sla_ms"], **h})

    @app.post("/api/v1/bid")
    def bid():
        """Real-time single bid (<15 ms SLA).
        ---
        tags: [serving]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [publisher_category]
              properties:
                publisher_category: {type: string, enum: [Travel_Rewards, Personal_Finance, Mainstream_News, Cash_Advance_Subprime, Gaming_Casual]}
                ssp_id: {type: string, example: ssp_alpha}
                ad_slot_position: {type: string, enum: [above_fold, below_fold, sidebar, interstitial]}
                content_credit_intent_score: {type: number, example: 0.72}
                device_tier: {type: string, enum: [low, mid, high]}
                os_type: {type: string, enum: [ios, android, windows, macos]}
                hour_of_day: {type: integer, example: 20}
                clean_room_match_flag: {type: integer, example: 1}
                in_market_travel_propensity: {type: number, example: 0.65}
                estimated_liquidity_bucket: {type: string, enum: [low, medium, high, prime]}
                historical_publisher_approval_index: {type: number}
                pacing_multiplier: {type: number, description: override lambda_t}
                include_curves: {type: boolean}
            example: {publisher_category: Travel_Rewards, ssp_id: ssp_alpha, content_credit_intent_score: 0.72, device_tier: high, clean_room_match_flag: 1, estimated_liquidity_bucket: high}
        responses:
          200: {description: "pCTR, pCVR, pApproval, expected_bounty, gross_ev_cpm, optimal_shaded_bid_cpm, final_paced_bid_cpm, win_probability, bid_decision, inference_latency_ms"}
          422: {description: Validation error}
        """
        t0 = time.perf_counter_ns()
        req = BidRequest(**(request.get_json(force=True, silent=False) or {}))
        r = eng().bid_records([req.record()], lam=req.pacing_multiplier, include_curves=req.include_curves)[0]
        r["server_latency_us"] = int((time.perf_counter_ns() - t0) / 1000)
        r["sla_ms"] = cfg["api"]["sla_ms"]
        r["sla_met"] = r["inference_latency_ms"] < cfg["api"]["sla_ms"]
        r["device"] = str(eng().fast_device)
        append_jsonl(LOG_DIR / "api_telemetry.jsonl", {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "route": "/api/v1/bid",
                                                       "decision": r["bid_decision"], "inference_ms": r["inference_latency_ms"], "server_us": r["server_latency_us"]})
        return jsonify(r)

    @app.post("/api/v1/trace")
    def trace():
        """Stage-by-stage trace of one bid decision (features -> heads -> calibration -> EV -> clearing price -> shading -> PID -> breaker -> decision).
        ---
        tags: [serving]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [publisher_category]
              properties:
                publisher_category: {type: string, example: Travel_Rewards}
                pacing_multiplier: {type: number}
                simulate_oe: {type: number, description: what-if circuit-breaker OE ratio}
        responses:
          200: {description: Per-stage outputs}
        """
        req = TraceRequest(**request.get_json(force=True))
        return jsonify(eng().trace(req.record(), req.pacing_multiplier, req.simulate_oe))

    @app.post("/api/v1/bid/batch")
    def bid_batch():
        """Vectorised GPU batch scoring for offline replay / counterfactuals.
        ---
        tags: [serving]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [requests]
              properties:
                requests: {type: array, items: {type: object}}
                pacing_multiplier: {type: number}
        responses:
          200: {description: Per-request bid results plus batch latency / throughput}
        """
        t0 = time.perf_counter_ns()
        req = BatchRequest(**request.get_json(force=True))
        recs = [r.record() for r in req.requests]
        res = eng().bid_records(recs, lam=req.pacing_multiplier, device=eng().device)
        el = (time.perf_counter_ns() - t0) / 1e6
        dec: dict[str, int] = {}
        for r in res:
            dec[r["bid_decision"]] = dec.get(r["bid_decision"], 0) + 1
        return jsonify({"n": len(res), "batch_latency_ms": round(el, 3), "throughput_per_s": round(len(res) / (el / 1000), 1),
                        "decision_counts": dec, "results": res})

    @app.post("/api/v1/simulation/auction-replay")
    def replay():
        """Counterfactual first-price replay: Naive CPA bidder vs Approval-Aware ESMM + shading + PID.
        ---
        tags: [simulation]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                n_impressions: {type: integer, example: 20000}
                seed: {type: integer, example: 7}
                budget_usd: {type: number}
                budget_fraction: {type: number, example: 0.4}
                use_circuit_breaker: {type: boolean}
        responses:
          200: {description: Spend, applications, approved cards, eCAC and net issuer profit for both bidders}
        """
        req = ReplayRequest(**(request.get_json(force=True, silent=True) or {}))
        t0 = time.perf_counter()
        with state["lock"]:
            res = simulate_auction_replay(eng(), test_df(), req.n_impressions, req.seed, req.budget_usd, req.budget_fraction, req.use_circuit_breaker)
        res["runtime_s"] = round(time.perf_counter() - t0, 3)
        return jsonify(res)

    @app.get("/api/v1/governance/audit")
    def audit():
        """Latest calibration metrics, publisher/SSP OE ratios and the ECOA Fair Lending report from output/metrics/.
        ---
        tags: [governance]
        responses:
          200: {description: Governance bundle}
          404: {description: Run the training pipeline first}
        """
        md = out_dir("metrics")
        def rd(n: str) -> Any:
            p = md / n
            return json.loads(p.read_text()) if p.exists() else None
        mm = rd("model_metrics.json")
        if mm is None:
            return jsonify({"error": "not_found", "message": "run the training pipeline first"}), 404
        return jsonify({"calibration": {"choices": mm["calibration"], "esmm_calibrated_ece": {h: mm["esmm_calibrated"][h]["ece"] for h in ("ctr", "cvr", "approval")},
                                        "esmm_raw_ece": {h: mm["esmm_raw"][h]["ece"] for h in ("ctr", "cvr", "approval")}},
                        "publisher_oe": rd("publisher_oe.json")["table"], "circuit_breaker_live": eng().breaker.snapshot(),
                        "ecoa_fair_lending": rd("ecoa_audit.json")})

    @app.get("/api/v1/model/metrics")
    def model_metrics():
        """Model performance report (ESMM vs CUDA XGBoost, calibration curves, delayed-feedback ablation, shader).
        ---
        tags: [governance]
        responses:
          200: {description: model_metrics.json}
        """
        p = out_dir("metrics") / "model_metrics.json"
        return (jsonify(json.loads(p.read_text())), 200) if p.exists() else (jsonify({"error": "not_found"}), 404)

    @app.get("/api/v1/circuit-breaker")
    def cb_status():
        """Live publisher / SSP circuit-breaker table.
        ---
        tags: [governance]
        responses:
          200: {description: Rolling OE ratios and throttle status}
        """
        e = eng()
        return jsonify({"penalty_threshold": e.breaker.pt, "throttle_threshold": e.breaker.tt, "rows": e.breaker.snapshot()})

    @app.post("/api/v1/circuit-breaker/inject")
    def cb_inject():
        """Inject a bot / incentivised-traffic spike on a publisher x SSP (observed approvals collapse vs expected).
        ---
        tags: [governance]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                publisher_category: {type: string, example: Personal_Finance}
                ssp_id: {type: string, example: ssp_alpha}
                n_applications: {type: integer, example: 300}
        responses:
          200: {description: Resulting status}
        """
        req = SpikeRequest(**(request.get_json(force=True, silent=True) or {}))
        st = eng().breaker.inject_incentivized_spike(req.publisher_category, req.ssp_id, req.n_applications)
        return jsonify({"injected": req.model_dump(), "status": st, "rows": eng().breaker.snapshot()})

    @app.post("/api/v1/circuit-breaker/reset")
    def cb_reset():
        """Reset the breaker to its seeded historical state.
        ---
        tags: [governance]
        responses:
          200: {description: Reset}
        """
        e = eng()
        e.breaker.reset()
        oe = out_dir("metrics") / "publisher_oe.json"
        if oe.exists():
            for r in json.loads(oe.read_text())["seed_events"]:
                e.breaker.record(r["publisher"], r["ssp"], r["expected"], r["observed"], r["n"])
        return jsonify({"rows": e.breaker.snapshot()})

    return app


def main() -> None:
    cfg = load_config()
    create_app().run(host=cfg["api"]["host"], port=cfg["api"]["port"], threaded=True, debug=False)


if __name__ == "__main__":
    main()
