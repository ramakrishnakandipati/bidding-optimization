"""Flask REST API with Swagger UI (/apidocs), structured errors and latency tracking."""
from __future__ import annotations
import time, uuid
from flask import Flask, jsonify, request, g
from flasgger import Swagger
from pydantic import BaseModel, Field, ValidationError, field_validator
from typing import Optional
import numpy as np
from ..utils.runtime import Runtime
from ..utils.device import load_config
from ..utils.logger import get_logger


class OptimizeIn(BaseModel):
    total_budget: float = Field(gt=0, le=5_000_000)
    bid_min: Optional[float] = Field(default=None, gt=0)
    bid_max: Optional[float] = Field(default=None, gt=0)
    channel_share: Optional[dict[str, list[float]]] = None
    campaign_ids: Optional[list[int]] = None
    method: str = "primal_dual"
    roas_floor: Optional[float] = Field(default=None, ge=0)

    @field_validator("method")
    @classmethod
    def _m(cls, v):
        if v not in ("primal_dual", "dual"): raise ValueError("method must be 'primal_dual' or 'dual'")
        return v

    @field_validator("channel_share")
    @classmethod
    def _cs(cls, v):
        for k, b in (v or {}).items():
            if len(b) != 2 or not (0 <= b[0] <= b[1] <= 1): raise ValueError(f"channel_share[{k}] must be [min,max] with 0<=min<=max<=1")
        return v


class StepIn(BaseModel):
    campaign_id: int = Field(ge=0)
    step: int = Field(ge=0, le=95, description="15-min step index (0..95)")
    spent_to_date: float = Field(ge=0)
    daily_budget: float = Field(gt=0)
    live_cpc: float = Field(gt=0)
    base_bid: float = Field(gt=0, description="portfolio baseline bid b*")
    prev_alpha: float = Field(default=1.0, ge=0, le=3)
    win_rate: float = Field(default=0.5, ge=0, le=1)
    pid_integral: float = 0.0
    pid_prev_err: float = 0.0


class SimIn(BaseModel):
    campaign_id: int = Field(default=0, ge=0)
    daily_budget: Optional[float] = Field(default=None, gt=0)
    cpc_spike: bool = False
    seed: int = 0


def create_app(runtime: Runtime | None = None) -> Flask:
    app = Flask(__name__); log = get_logger("api", "api.log")
    app.config["JSON_SORT_KEYS"] = False
    app.config["SWAGGER"] = {"title": "Budget Pacing & Portfolio Optimizer API", "uiversion": 3, "version": "1.0"}
    Swagger(app)
    rt = runtime or Runtime()
    if rt.ready:                                     # warm up CUDA kernels so first request is fast
        try: rt.optimize(10000.0, method='dual', campaign_ids=list(range(50)))
        except Exception: pass

    @app.before_request
    def _t0(): g.t0 = time.perf_counter(); g.rid = uuid.uuid4().hex[:8]

    @app.after_request
    def _lat(resp):
        ms = (time.perf_counter() - g.t0) * 1000
        resp.headers["X-Latency-Ms"] = f"{ms:.2f}"; resp.headers["X-Request-Id"] = g.rid
        log.info("%s %s %s %.1fms rid=%s", request.method, request.path, resp.status_code, ms, g.rid)
        return resp

    def ok(payload):
        payload["latency_ms"] = round((time.perf_counter() - g.t0) * 1000, 2); payload["request_id"] = g.rid
        return jsonify(payload)

    def err(code, kind, msg, details=None):
        r = jsonify({"error": {"type": kind, "message": msg, "details": details}, "latency_ms": round((time.perf_counter() - g.t0) * 1000, 2), "request_id": g.rid})
        r.status_code = code; return r

    @app.errorhandler(ValidationError)
    def _val(e): return err(400, "validation_error", "Invalid request body", [{"loc": list(x["loc"]), "msg": x["msg"]} for x in e.errors(include_url=False, include_context=False)])

    @app.errorhandler(404)
    def _404(e): return err(404, "not_found", f"No route {request.path}")

    @app.errorhandler(405)
    def _405(e): return err(405, "method_not_allowed", f"{request.method} not allowed on {request.path}")

    @app.errorhandler(Exception)
    def _500(e):
        from werkzeug.exceptions import HTTPException
        if isinstance(e, HTTPException): return err(e.code, e.name.lower().replace(" ", "_"), e.description)
        log.exception("unhandled"); return err(500, "internal_error", str(e))

    def body(model):
        data = request.get_json(silent=True)
        if data is None: raise ValidationError.from_exception_data(model.__name__, [{"type": "missing", "loc": ("body",), "input": None}])
        return model(**data)

    def need_models():
        if not rt.ready: raise RuntimeError("Models not trained yet: run `python run_e2e_pipeline.py` first")

    @app.get("/health")
    def health():
        """Service health, CUDA availability and loaded model versions.
        ---
        tags: [System]
        responses:
          200: {description: Health payload}
        """
        return ok(rt.health())

    @app.post("/api/v1/portfolio/optimize")
    def optimize():
        """Run the GPU portfolio solver (macro budget allocation).
        ---
        tags: [Portfolio]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [total_budget]
              properties:
                total_budget: {type: number, example: 55000}
                bid_min: {type: number, example: 0.05}
                bid_max: {type: number, example: 20}
                method: {type: string, enum: [primal_dual, dual], example: primal_dual}
                roas_floor: {type: number, example: 2.5}
                campaign_ids: {type: array, items: {type: integer}}
                channel_share:
                  type: object
                  example: {"Paid Search": [0.25, 0.45], "Paid Social": [0.15, 0.45], "Hospitality/Travel Metasearch": [0.15, 0.5]}
        responses:
          200: {description: Optimal bids, channel allocations, expected revenue and shadow price}
          400: {description: Validation error}
        """
        need_models(); p = body(OptimizeIn)
        o = rt.optimize(p.total_budget, p.bid_min, p.bid_max, p.channel_share, p.campaign_ids, p.method, p.roas_floor)
        r, base = o["res"], o["base"]; ids = o["ids"]
        bids = r["b"].cpu().numpy()
        top = np.argsort(-r["revenue_i"].cpu().numpy())[:20]
        return ok({"method": r["method"], "device": str(rt.dev), "n_campaigns": int(len(ids)), "lambda_star": r["lambda"], "solve_ms": round(r["solve_seconds"] * 1000, 2),
                   "expected_revenue": r["total_revenue"], "expected_cost": r["total_cost"], "budget": p.total_budget,
                   "baseline_revenue": base["total_revenue"], "revenue_lift_pct": 100 * (r["total_revenue"] / base["total_revenue"] - 1),
                   "channel_allocations": o["channels"], "baseline_channel_allocations": o["base_channels"], "kkt": o["kkt"],
                   "optimal_bids": {str(int(ids[i])): round(float(bids[i]), 4) for i in range(len(ids))} if len(ids) <= 1000 else None,
                   "top_campaigns": [{"campaign_id": int(ids[i]), "bid": float(bids[i]), "revenue": float(r["revenue_i"][i]), "cost": float(r["cost_i"][i])} for i in top]})

    @app.post("/api/v1/pacing/step")
    def pacing_step():
        """Real-time intraday pacing inference with guardrails.
        ---
        tags: [Pacing]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [campaign_id, step, spent_to_date, daily_budget, live_cpc, base_bid]
              properties:
                campaign_id: {type: integer, example: 3}
                step: {type: integer, example: 40, description: "15-min step index 0..95"}
                spent_to_date: {type: number, example: 80.0}
                daily_budget: {type: number, example: 200.0}
                live_cpc: {type: number, example: 0.18}
                base_bid: {type: number, example: 1.07}
                prev_alpha: {type: number, example: 0.9}
                win_rate: {type: number, example: 0.5}
        responses:
          200: {description: Pacing multiplier, effective bid, guardrail flags and fallback status}
          400: {description: Validation error}
        """
        need_models(); p = body(StepIn)
        if p.campaign_id >= len(rt.camp): raise ValidationError.from_exception_data("StepIn", [{"type": "value_error", "loc": ("campaign_id",), "input": p.campaign_id, "ctx": {"error": "unknown campaign"}}])
        return ok(rt.pacing_step(p.campaign_id, p.step, p.spent_to_date, p.daily_budget, p.live_cpc, p.base_bid, p.prev_alpha, p.win_rate, p.pid_integral, p.pid_prev_err))

    @app.post("/api/v1/simulate/day")
    def simulate_day():
        """Full 24h counterfactual: SAC vs PID vs Linear vs Unpaced.
        ---
        tags: [Simulation]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                campaign_id: {type: integer, example: 3}
                daily_budget: {type: number, example: 200}
                cpc_spike: {type: boolean, example: true}
                seed: {type: integer, example: 7}
        responses:
          200: {description: Per-policy metrics and 96-step traces}
        """
        need_models(); p = body(SimIn)
        if p.campaign_id >= len(rt.camp): raise ValidationError.from_exception_data("SimIn", [{"type": "value_error", "loc": ("campaign_id",), "input": p.campaign_id, "ctx": {"error": "unknown campaign"}}])
        return ok(rt.simulate_day(p.campaign_id, p.daily_budget, p.cpc_spike, p.seed))

    @app.get("/api/v1/flows")
    def flows():
        """End-to-end flow report: 5 flows x 2 campaigns with per-stage, per-flow and overall metrics.
        ---
        tags: [Flows]
        parameters:
          - {in: query, name: id, type: string, description: "Flow id A-E (omit for all)"}
          - {in: query, name: series, type: boolean, default: false, description: "Include plot series (large)"}
          - {in: query, name: rebuild, type: boolean, default: false, description: "Recompute instead of reading output/metrics/flows_report.json"}
        responses:
          200: {description: Flow report}
          404: {description: Unknown flow id}
        """
        import json
        from pathlib import Path
        from ..models.flows import build_flows
        need_models()
        fp = Path(__file__).resolve().parents[2] / "output" / "metrics" / "flows_report.json"
        if request.args.get("rebuild") == "true" or not fp.exists():
            rep = build_flows(rt.cfg, rt)
        else:
            rep = json.loads(fp.read_text(encoding="utf-8"))
        fid = request.args.get("id")
        if fid:
            sel = [f for f in rep["flows"] if f["id"] == fid.upper()]
            if not sel: return err(404, "not_found", f"unknown flow id {fid}")
            rep = {"flows": sel, "overall": rep["overall"]}
        if request.args.get("series") != "true":
            for f in rep["flows"]:
                for e in f["examples"]: e.pop("series", None)
        return ok(rep)

    return app


if __name__ == "__main__":
    cfg = load_config()
    create_app().run(host=cfg["api"]["host"], port=cfg["api"]["port"], debug=False, threaded=False)
