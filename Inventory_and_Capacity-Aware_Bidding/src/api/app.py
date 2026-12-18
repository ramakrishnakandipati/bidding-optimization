"""Flask REST API (Flasgger/Swagger at /apidocs) serving the GPU capacity-aware bidder."""
from __future__ import annotations
import json, time, threading
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from flask import Flask, jsonify, request, Response
from flask_cors import CORS
from flasgger import Swagger
from pydantic import BaseModel, Field, ValidationError, model_validator
from typing import Optional, Literal

from ..utils.gpu_utils import OUT, load_config, gpu_info, ensure_dirs
from ..utils.logger import get_logger
from ..optimizer.capacity_bidder import CapacityBidder, ACTIONS

log = get_logger("api", "api.log")
MODEL_VERSION = "capacity-aware-bidder-1.0.0"


class SingleBidRequest(BaseModel):
    item_id: int = -1
    vertical: Literal["hospitality_room", "ecommerce_sku"] = "hospitality_room"
    total_capacity: float = Field(gt=0)
    remaining_units: float = Field(ge=0)
    days_to_expiration: float = Field(ge=0, le=365)
    organic_demand_forecast: float = Field(ge=0)
    unit_net_margin: float = Field(gt=0)
    self_price: float = Field(gt=0)
    lowest_competitor_price: float = Field(gt=0)
    second_lowest_price: Optional[float] = Field(default=None, gt=0)
    pickup_last_7d: float = Field(default=0.0, ge=0)
    historical_avg_pickup: float = Field(default=0.0, ge=0)
    expiry_date_idx: int = -1
    expected_cpc: Optional[float] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _chk(self):
        if self.remaining_units > self.total_capacity:
            raise ValueError("remaining_units cannot exceed total_capacity")
        if self.second_lowest_price is None:
            self.second_lowest_price = self.lowest_competitor_price * 1.02
        return self


class InventoryAlert(BaseModel):
    item_id: int
    event_type: Literal["stockout", "group_booking", "restock"]
    units: int = Field(default=0, ge=0)
    expiry_date_idx: Optional[int] = None
    ttl_seconds: float = Field(default=3600, gt=0, le=7 * 86400)
    reason: str = ""


BATCH_REQUIRED = ["total_capacity", "remaining_units", "days_to_expiration", "organic_demand_forecast",
                  "unit_net_margin", "self_price", "lowest_competitor_price"]
BATCH_OPTIONAL = ["item_id", "vertical", "second_lowest_price", "pickup_last_7d", "historical_avg_pickup", "expiry_date_idx", "expected_cpc"]


class Stats:
    def __init__(self):
        self.lock = threading.Lock(); self.req = {}; self.lat_sum = {}; self.items = 0; self.actions = {a: 0 for a in ACTIONS}

    def add(self, ep, status, dt):
        with self.lock:
            k = (ep, status); self.req[k] = self.req.get(k, 0) + 1; self.lat_sum[ep] = self.lat_sum.get(ep, 0.0) + dt


def create_app(cfg: dict | None = None, bidder: CapacityBidder | None = None) -> Flask:
    cfg = cfg or load_config(); ensure_dirs()
    app = Flask(__name__); CORS(app)
    app.config["JSON_SORT_KEYS"] = False
    app.config["SWAGGER"] = {"title": "Capacity-Aware Bidding API", "uiversion": 3, "doc_expansion": "list", "auth": "{}"}
    Swagger(app, template={"info": {"title": "Capacity-Aware Bidding API", "version": "1.0.0",
            "description": "Shadow-price-adjusted, parity-aware bidding on GPU (PyTorch + XGBoost CUDA)."}})
    bidder = bidder or CapacityBidder.from_artifacts(cfg)
    st = Stats(); t_start = time.time()
    # warm-up so first request is fast
    bidder.score_single(dict(total_capacity=100, remaining_units=50, days_to_expiration=10, organic_demand_forecast=20,
                             unit_net_margin=50, self_price=100, lowest_competitor_price=100))
    bidder.score_batch(pd.DataFrame([dict(total_capacity=100, remaining_units=50, days_to_expiration=10, organic_demand_forecast=20,
                                          unit_net_margin=50, self_price=100, lowest_competitor_price=100)]))
    app.bidder = bidder; app.stats = st

    @app.before_request
    def _t0():
        request._t0 = time.perf_counter()

    @app.after_request
    def _log(resp):
        dt = time.perf_counter() - getattr(request, "_t0", time.perf_counter())
        ep = request.path; st.add(ep, resp.status_code, dt)
        log.info("%s %s -> %d (%.1f ms)", request.method, ep, resp.status_code, dt * 1e3)
        return resp

    def err(msg, code=400, **kw):
        return jsonify({"error": msg, **kw}), code

    @app.errorhandler(Exception)
    def _unhandled(e):
        from werkzeug.exceptions import HTTPException
        if isinstance(e, HTTPException):
            return jsonify({"error": e.description}), e.code
        log.exception("unhandled error"); return jsonify({"error": "internal error", "detail": str(e)}), 500

    @app.get("/health")
    def health():
        """Service health, compute device and model versions.
        ---
        tags: [System]
        responses:
          200:
            description: Service is healthy
        """
        g = gpu_info()
        return jsonify({"status": "ok", "device": g["device"], "gpu_name": g["gpu_name"], "vram_total_gb": g["vram_total_gb"],
                        "vram_allocated_mb": g["vram_allocated_mb"], "vram_reserved_mb": g["vram_reserved_mb"],
                        "torch": g["torch"], "cuda_runtime": g["cuda_runtime"], "xgboost_device": bidder.xgb.device,
                        "models": {"demand_shadow_price": "nb-mlp-1.0", "parity_pcvr_xgb": "xgb-hist-monotone-1.0",
                                   "monotone_pcvr_net": "mono-net-1.0", "bidder": MODEL_VERSION},
                        "active_overrides": len(bidder.overrides), "uptime_s": round(time.time() - t_start, 1)})

    @app.post("/api/v1/bid/single")
    def bid_single():
        """Real-time bid decision for one SKU / room-date.
        ---
        tags: [Bidding]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [total_capacity, remaining_units, days_to_expiration, organic_demand_forecast, unit_net_margin, self_price, lowest_competitor_price]
              properties:
                item_id: {type: integer, example: 7}
                vertical: {type: string, enum: [hospitality_room, ecommerce_sku], example: hospitality_room}
                total_capacity: {type: number, example: 100}
                remaining_units: {type: number, example: 40}
                days_to_expiration: {type: number, example: 12}
                organic_demand_forecast: {type: number, example: 25}
                unit_net_margin: {type: number, example: 80}
                self_price: {type: number, example: 200}
                lowest_competitor_price: {type: number, example: 198}
                second_lowest_price: {type: number, example: 205}
        responses:
          200: {description: Bid decision}
          400: {description: Validation error}
        """
        try:
            req = SingleBidRequest(**(request.get_json(force=True, silent=True) or {}))
        except ValidationError as e:
            return err("validation failed", details=json.loads(e.json()))
        t0 = time.perf_counter()
        r = bidder.score_single(req.model_dump(exclude_none=True))
        r["price_gap_pct"] = (req.self_price - req.lowest_competitor_price) / req.self_price
        r["latency_ms"] = round((time.perf_counter() - t0) * 1e3, 3); r["device"] = "cpu(single-item fast path)"
        with st.lock: st.items += 1; st.actions[r["action"]] += 1
        return jsonify(r)

    @app.post("/api/v1/bid/batch")
    def bid_batch():
        """GPU-vectorised batch scoring (up to 50,000 items per call).
        ---
        tags: [Bidding]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [items]
              properties:
                items:
                  type: array
                  items:
                    type: object
                    properties:
                      item_id: {type: integer}
                      total_capacity: {type: number}
                      remaining_units: {type: number}
                      days_to_expiration: {type: number}
                      organic_demand_forecast: {type: number}
                      unit_net_margin: {type: number}
                      self_price: {type: number}
                      lowest_competitor_price: {type: number}
        responses:
          200: {description: Scored items + summary}
          400: {description: Validation error}
        """
        body = request.get_json(force=True, silent=True) or {}
        items = body.get("items")
        if not isinstance(items, list) or not items:
            return err("'items' must be a non-empty list")
        if len(items) > cfg["api"]["max_batch"]:
            return err(f"batch too large (max {cfg['api']['max_batch']})", 413)
        df = pd.DataFrame(items)
        miss = [c for c in BATCH_REQUIRED if c not in df]
        if miss: return err("missing required fields", missing=miss)
        try:
            for c in BATCH_REQUIRED: df[c] = pd.to_numeric(df[c])
        except Exception:
            return err("non-numeric values in numeric fields")
        if df[BATCH_REQUIRED].isna().any().any() or (df[["total_capacity", "self_price", "lowest_competitor_price", "unit_net_margin"]] <= 0).any().any() \
                or (df["remaining_units"] < 0).any() or (df["remaining_units"] > df["total_capacity"]).any():
            return err("invalid values (non-positive capacity/price/margin, negative or > capacity remaining units, or NaN)")
        t0 = time.perf_counter()
        r = bidder.score_batch(df)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1e3
        counts = r["action"].value_counts().to_dict()
        with st.lock:
            st.items += len(r)
            for a, c in counts.items(): st.actions[a] += int(c)
        cols = ["item_id", "sellout_prob", "shadow_price", "incremental_margin", "adj_pcvr", "optimal_cpc", "bid_modifier_pct", "action"]
        return jsonify({"n": len(r), "latency_ms": round(dt, 2), "items_per_sec": round(len(r) / max(dt / 1e3, 1e-9)),
                        "device": str(bidder.device), "action_counts": counts,
                        "totals": {"mean_shadow_price": float(r.shadow_price.mean()), "mean_optimal_cpc": float(r.optimal_cpc.mean())},
                        "results": json.loads(r[cols].round(5).to_json(orient="records"))})

    @app.post("/api/v1/webhook/inventory-alert")
    def inventory_alert():
        """Sub-minute circuit breaker: sudden stockout / group booking / restock.
        ---
        tags: [Circuit breaker]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [item_id, event_type]
              properties:
                item_id: {type: integer, example: 7}
                event_type: {type: string, enum: [stockout, group_booking, restock], example: stockout}
                units: {type: integer, example: 30}
                expiry_date_idx: {type: integer, example: 12}
                ttl_seconds: {type: number, example: 3600}
        responses:
          200: {description: Override applied}
          400: {description: Validation error}
        """
        try:
            a = InventoryAlert(**(request.get_json(force=True, silent=True) or {}))
        except ValidationError as e:
            return err("validation failed", details=json.loads(e.json()))
        if a.event_type == "stockout":
            bidder.overrides.set(a.item_id, a.expiry_date_idx, "throttle", 0, a.ttl_seconds, a.reason or "stockout")
        elif a.event_type == "group_booking":
            if a.units <= 0: return err("group_booking requires units > 0")
            bidder.overrides.set(a.item_id, a.expiry_date_idx, "reduce", a.units, a.ttl_seconds, a.reason or "group booking")
        else:
            bidder.overrides.clear(a.item_id)
        log.info("inventory alert %s", a.model_dump())
        return jsonify({"status": "applied", "event_type": a.event_type, "item_id": a.item_id,
                        "effect": {"stockout": "THROTTLE_CAPACITY_FULL forced (zero-bid)", "group_booking": f"remaining units reduced by {a.units}",
                                   "restock": "overrides cleared"}[a.event_type],
                        "active_overrides": bidder.overrides.active()})

    @app.get("/api/v1/overrides")
    def overrides():
        """List active circuit-breaker overrides.
        ---
        tags: [Circuit breaker]
        responses:
          200: {description: Active overrides}
        """
        return jsonify({"active_overrides": bidder.overrides.active()})

    @app.delete("/api/v1/overrides")
    def clear_overrides():
        """Clear all overrides.
        ---
        tags: [Circuit breaker]
        responses:
          200: {description: Cleared}
        """
        bidder.overrides.clear(); return jsonify({"status": "cleared"})

    @app.get("/api/v1/metrics/summary")
    def metrics_summary():
        """Latest offline evaluation metrics and plot artifact paths.
        ---
        tags: [Metrics]
        responses:
          200: {description: Metrics summary}
        """
        out = {}
        for n in ("model_metrics", "backtest"):
            p = OUT / "metrics" / f"{n}.json"
            out[n] = json.loads(p.read_text()) if p.exists() else None
        out["plots"] = sorted(str(p.relative_to(OUT.parent)).replace("\\", "/") for p in (OUT / "plots").glob("*.png"))
        out["screenshots"] = sorted(str(p.relative_to(OUT.parent)).replace("\\", "/") for p in (OUT / "screenshots").glob("*.png"))
        return jsonify(out)

    @app.get("/api/v1/flows")
    def flows():
        """End-to-end flow report: 5 flows x 2 examples with per-stage, per-flow and overall metrics.
        ---
        tags: [Flows]
        parameters:
          - {in: query, name: id, type: string, enum: [A, B, C, D, E], description: "Return a single flow (plus overall metrics)"}
          - {in: query, name: rebuild, type: boolean, default: false, description: "Recompute instead of reading output/metrics/flows_report.json"}
          - {in: query, name: series, type: boolean, default: false, description: "Include plot series (price-gap and load-factor curves)"}
        responses:
          200: {description: Flow report}
          404: {description: Unknown flow id}
        """
        fp = OUT / "metrics" / "flows_report.json"
        if request.args.get("rebuild", "false").lower() == "true" or not fp.exists():
            from ..evaluation.flows import build_flows
            rep = build_flows(cfg, bidder)
        else:
            rep = json.loads(fp.read_text())
        fid = request.args.get("id")
        if fid:
            sel = [f for f in rep["flows"] if f["id"] == fid.upper()]
            if not sel: return err(f"unknown flow id {fid}", 404)
            rep = {"flows": sel, "overall": rep["overall"], "stages": rep["stages"], "generated": rep["generated"]}
        if request.args.get("series", "false").lower() != "true":
            for f in rep["flows"]:
                for e in f["examples"]: e.pop("series", None)
        return jsonify(rep)

    @app.get("/metrics")
    def prom():
        """Prometheus-style metrics.
        ---
        tags: [System]
        responses:
          200: {description: text/plain exposition format}
        """
        g = gpu_info(); L = []
        L.append("# TYPE bidder_http_requests_total counter")
        with st.lock:
            for (ep, code), n in st.req.items(): L.append(f'bidder_http_requests_total{{endpoint="{ep}",status="{code}"}} {n}')
            L.append("# TYPE bidder_http_latency_seconds_sum counter")
            for ep, s in st.lat_sum.items(): L.append(f'bidder_http_latency_seconds_sum{{endpoint="{ep}"}} {s:.6f}')
            L.append("# TYPE bidder_items_scored_total counter"); L.append(f"bidder_items_scored_total {st.items}")
            for a, n in st.actions.items(): L.append(f'bidder_action_total{{action="{a}"}} {n}')
        L += ["# TYPE bidder_active_overrides gauge", f"bidder_active_overrides {len(bidder.overrides)}",
              "# TYPE bidder_gpu_memory_allocated_mb gauge", f"bidder_gpu_memory_allocated_mb {g['vram_allocated_mb']}",
              "# TYPE bidder_cuda_available gauge", f"bidder_cuda_available {1 if g['device']=='cuda' else 0}"]
        return Response("\n".join(L) + "\n", mimetype="text/plain")

    return app


if __name__ == "__main__":
    c = load_config()
    create_app(c).run(host=c["api"]["host"], port=c["api"]["port"], threaded=True)
