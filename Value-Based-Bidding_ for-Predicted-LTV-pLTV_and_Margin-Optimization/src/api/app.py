"""Production Flask REST API (Flasgger docs at /apidocs)."""
from __future__ import annotations

import time
import uuid
from typing import Literal, Optional

import numpy as np
import pandas as pd
from flasgger import Swagger
from flask import Flask, g, jsonify, request
from pydantic import BaseModel, Field, ValidationError

from ..data.generator import CHANNELS, DEVICES, GEO_TIERS, LOYALTY, TIERS, VERTICALS
from ..evaluation.metrics import compare_bidding
from ..utils.device import ROOT, load_config, out_dir
from ..utils.logger import get_logger
from ..valuation.oci_formatter import hash_email
from ..valuation.scoring_service import ScoringService
from ..valuation.vbb_engine import VBBEngine, VBBParams, translate_troas

log = get_logger("vbb.api", "api.log.jsonl")

Vertical = Literal[tuple(VERTICALS)]  # type: ignore
Channel = Literal[tuple(CHANNELS)]  # type: ignore
Tier = Literal[tuple(TIERS)]  # type: ignore
Loyalty = Literal[tuple(LOYALTY)]  # type: ignore
Device = Literal[tuple(DEVICES)]  # type: ignore
Geo = Literal[tuple(GEO_TIERS)]  # type: ignore


class Event(BaseModel):
    gross_value: float = Field(gt=0, le=1_000_000)
    tier_margin_rate: float = Field(ge=0.0, le=1.0)
    variable_fulfillment_cost: float = Field(ge=0)
    room_or_sku_tier: Tier = TIERS[1]
    vertical: Vertical = VERTICALS[0]
    channel: Channel = CHANNELS[1]
    device: Device = "Mobile"
    geo_tier: Geo = "Tier 1"
    promo_discount_pct: float = Field(0.0, ge=0, le=0.95)
    length_of_stay_or_units: int = Field(1, ge=1, le=60)
    lead_time_days: int = Field(0, ge=0, le=730)
    is_refundable: int = Field(0, ge=0, le=1)
    is_new_customer: int = Field(1, ge=0, le=1)
    loyalty_tier: Loyalty = "None"
    conversion_id: Optional[str] = None
    conversion_timestamp: Optional[str] = None
    gclid: Optional[str] = None
    fbclid: Optional[str] = None
    email: Optional[str] = None
    hashed_email: Optional[str] = None


def create_app(cfg: dict | None = None, service: ScoringService | None = None) -> Flask:
    cfg = cfg or load_config()
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    app.json.sort_keys = False
    Swagger(app, template={"info": {"title": "VBB pLTV & Margin Optimizer API", "version": "1.0.0",
                                    "description": "Real-time Expected Net Contribution Margin scoring + OCI payload generation."}})
    svc = service or ScoringService(cfg)
    app.config["svc"] = svc
    max_batch = cfg["api"]["max_batch"]

    @app.before_request
    def _t0():
        g.t0 = time.perf_counter()

    @app.after_request
    def _log(resp):
        ms = (time.perf_counter() - g.t0) * 1000
        resp.headers["X-Latency-Ms"] = f"{ms:.2f}"
        if request.path.startswith("/api/"):
            log.info(f"{request.method} {request.path} {resp.status_code} {ms:.1f}ms")
        return resp

    def err(code, msg, details=None):
        return jsonify({"error": msg, "details": details}), code

    def lat():
        return round((time.perf_counter() - g.t0) * 1000, 2)

    def to_df(events: list[Event]) -> pd.DataFrame:
        rows = []
        now = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s")
        for e in events:
            d = e.model_dump()
            d["conversion_id"] = d["conversion_id"] or f"CNV-{uuid.uuid4().hex[:10]}"
            d["conversion_timestamp"] = pd.Timestamp(d["conversion_timestamp"]).tz_localize(None) if d["conversion_timestamp"] else now
            d["hashed_email"] = d["hashed_email"] or (hash_email(d["email"]) if d["email"] else "")
            d["gclid"], d["fbclid"] = d["gclid"] or "", d["fbclid"] or ""
            rows.append(d)
        return pd.DataFrame(rows)

    def breakdown(r) -> dict:
        return {"gross_value": round(float(r.gross_value), 2), "gross_margin": round(float(r.gross_margin), 2),
                "variable_cost": round(float(r.variable_fulfillment_cost), 2),
                "immediate_net_margin_before_risk": round(float(r.gross_margin - r.variable_fulfillment_cost), 2),
                "cancel_haircut": round(float(r.cancel_haircut), 2),
                "immediate_net_margin": round(float(r.immediate_net_margin), 2),
                "p_cancel": round(float(r.p_cancel), 4), "p_repeat": round(float(r.p_repeat), 4),
                "expected_repeat_margin": round(float(r.e_margin), 2),
                "predicted_pltv_net": round(float(r.predicted_pltv_net), 2), "v_raw": round(float(r.v_raw), 2),
                "vbb_upload_value": round(float(r.v_bid), 2), "clamped_flag": bool(r.clamped),
                "clamp_reason": "floor" if r.floored else ("cap" if r.capped else None)}

    @app.get("/api/v1/health")
    def health():
        """Service health, device, VRAM and model versions.
        ---
        tags: [System]
        responses:
          200: {description: Service status}
        """
        h = svc.health()
        h["latency_ms"] = lat()
        return jsonify(h)

    @app.post("/api/v1/score/single")
    def score_single():
        """Score one booking/order and return the VBB breakdown + Google OCI JSON.
        ---
        tags: [Scoring]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [gross_value, tier_margin_rate, variable_fulfillment_cost]
              properties:
                gross_value: {type: number, example: 640.0}
                tier_margin_rate: {type: number, example: 0.42}
                variable_fulfillment_cost: {type: number, example: 70.0}
                room_or_sku_tier: {type: string, example: "Deluxe/Mid"}
                vertical: {type: string, example: "Hospitality"}
                channel: {type: string, example: "Paid Search Non-Brand"}
                promo_discount_pct: {type: number, example: 0.1}
                length_of_stay_or_units: {type: integer, example: 3}
                lead_time_days: {type: integer, example: 45}
                is_refundable: {type: integer, example: 1}
                is_new_customer: {type: integer, example: 1}
                loyalty_tier: {type: string, example: "None"}
                gclid: {type: string, example: "Cj0KCQ-demo-click-id"}
                email: {type: string, example: "guest@example.com"}
        responses:
          200: {description: Scored event}
          422: {description: Validation error}
        """
        try:
            ev = Event(**(request.get_json(silent=True) or {}))
        except ValidationError as e:
            return err(422, "validation_error", e.errors(include_url=False, include_context=False))
        df = to_df([ev])
        r = next(svc.score(df).itertuples())
        res = {"conversion_id": r.conversion_id, **breakdown(r), "model": svc.serving}
        if r.gclid:
            res["google_ads_oci"] = svc.oci.google_upload_request([svc.oci.google_click_conversion(
                gclid=r.gclid, order_id=r.conversion_id, conversion_time=r.conversion_timestamp, value=r.v_bid,
                hashed_email=r.hashed_email or None)])
        res["meta_capi"] = svc.oci.meta_request([svc.oci.meta_event(
            event_id=r.conversion_id, event_time=r.conversion_timestamp, value=r.v_bid, predicted_ltv=r.predicted_pltv_net,
            hashed_email=r.hashed_email or None, fbclid=r.fbclid or None)])
        res["latency_ms"] = lat()
        return jsonify(res)

    @app.post("/api/v1/score/batch")
    def score_batch():
        """GPU-accelerated batch scoring (<= 10,000 events) with cohort summary.
        ---
        tags: [Scoring]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              properties:
                events:
                  type: array
                  items: {type: object}
                include_events: {type: boolean, example: true}
                bucketing: {type: boolean, example: false}
                min_bid_value: {type: number}
                max_bid_value: {type: number}
        responses:
          200: {description: Scored batch}
          413: {description: Batch too large}
          422: {description: Validation error}
        """
        body = request.get_json(silent=True) or {}
        evs = body.get("events")
        if not isinstance(evs, list) or not evs:
            return err(422, "validation_error", "'events' must be a non-empty list")
        if len(evs) > max_batch:
            return err(413, f"batch too large; max {max_batch}")
        try:
            events = [Event(**e) for e in evs]
        except ValidationError as e:
            return err(422, "validation_error", e.errors(include_url=False, include_context=False)[:5])
        eng = svc.engine
        if "min_bid_value" in body or "max_bid_value" in body:
            p = VBBParams(**{**svc.params.__dict__, "v_min": body.get("min_bid_value", svc.params.v_min),
                             "v_max": body.get("max_bid_value", svc.params.v_max), "cap_mode": "fixed"})
            eng = VBBEngine(p)
        sc = svc.score(to_df(events), engine=eng, bucketing=body.get("bucketing"))
        summary = {"n": len(sc), "total_gross_value": round(float(sc.gross_value.sum()), 2),
                   "total_vbb_value": round(float(sc.v_bid.sum()), 2), "mean_vbb_value": round(float(sc.v_bid.mean()), 2),
                   "mean_p_cancel": round(float(sc.p_cancel.mean()), 4), "mean_p_repeat": round(float(sc.p_repeat.mean()), 4),
                   "clamped_count": int(sc.clamped.sum()), "floored_count": int(sc.floored.sum()), "capped_count": int(sc.capped.sum()),
                   "vbb_to_gross_ratio": round(float(sc.v_bid.sum() / sc.gross_value.sum()), 4),
                   "by_channel": {k: round(float(v), 2) for k, v in sc.groupby("channel").v_bid.mean().items()}}
        res = {"summary": summary, "model": svc.serving, "device": str(svc.device)}
        if body.get("include_events", True):
            res["events"] = [{"conversion_id": r.conversion_id, **breakdown(r)} for r in sc.itertuples()]
        res["latency_ms"] = lat()
        return jsonify(res)

    @app.post("/api/v1/oci/adjustment")
    def oci_adjustment():
        """Build a Google Ads RETRACTION / RESTATEMENT conversion adjustment payload.
        ---
        tags: [OCI]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [order_id, adjustment_type]
              properties:
                order_id: {type: string, example: "CNV-00012345"}
                adjustment_type: {type: string, enum: [RETRACTION, RESTATEMENT]}
                gclid: {type: string}
                conversion_time: {type: string, example: "2025-03-01 10:00:00"}
                adjustment_time: {type: string, example: "2025-03-09 08:30:00"}
                restatement_value: {type: number, example: 410.0}
        responses:
          200: {description: Adjustment payload}
          422: {description: Validation error}
        """
        b = request.get_json(silent=True) or {}
        if not b.get("order_id") or str(b.get("adjustment_type", "")).upper() not in ("RETRACTION", "RESTATEMENT"):
            return err(422, "validation_error", "order_id and adjustment_type (RETRACTION|RESTATEMENT) are required")
        try:
            a = svc.oci.google_adjustment(order_id=b["order_id"], adjustment_type=b["adjustment_type"],
                                          adjustment_time=b.get("adjustment_time") or pd.Timestamp.now(tz="UTC"),
                                          gclid=b.get("gclid"), conversion_time=b.get("conversion_time"),
                                          restatement_value=b.get("restatement_value"))
        except (ValueError, TypeError) as e:
            return err(422, "validation_error", str(e))
        return jsonify({"payload": svc.oci.google_adjustment_request([a]), "latency_ms": lat()})

    _hold = {}

    @app.post("/api/v1/simulate/troas")
    def simulate_troas():
        """Recommend a Net-Margin tROAS and project profit uplift vs gross-revenue bidding (holdout replay).
        ---
        tags: [Simulation]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                gross_troas: {type: number, example: 4.0}
                budget_fraction: {type: number, example: 0.35}
        responses:
          200: {description: Recommendation}
          422: {description: Validation error}
        """
        b = request.get_json(silent=True) or {}
        try:
            gt = float(b.get("gross_troas", cfg["troas"]["gross_troas"]))
            bf = float(b.get("budget_fraction", cfg["simulation"]["budget_fraction"]))
            assert gt > 0 and 0 < bf <= 1
        except (ValueError, TypeError, AssertionError):
            return err(422, "validation_error", "gross_troas > 0 and 0 < budget_fraction <= 1 required")
        if "df" not in _hold:
            _hold["df"] = pd.read_parquet(out_dir(cfg, "data") / "holdout_scored.parquet")
        df = _hold["df"]
        sim = {**cfg["simulation"], "budget_fraction": bf}
        c = compare_bidding(df, df["v_bid"].to_numpy(), sim, cfg["seed"])
        t = translate_troas(gt, df.v_bid.sum(), df.gross_value.sum())
        return jsonify({**t, "recommendation": f"Move target from gross tROAS {gt:.2f} to net-margin tROAS {t['net_troas']:.2f}",
                        "projected": {"gross_bidding": {k: c["gross"][k] for k in ("net_margin", "net_profit", "net_margin_roas", "wasted_share")},
                                      "vbb": {k: c["vbb"][k] for k in ("net_margin", "net_profit", "net_margin_roas", "wasted_share")},
                                      "net_profit_uplift": c["net_profit_uplift"], "net_profit_uplift_pct": c["net_profit_uplift_pct"],
                                      "net_margin_uplift_pct": c["net_margin_uplift_pct"]},
                        "basis": f"replay of {len(df):,} time-ordered holdout conversions (synthetic)", "latency_ms": lat()})

    @app.errorhandler(404)
    def _404(e):
        return err(404, "not_found")

    @app.errorhandler(500)
    def _500(e):
        log.exception("unhandled")
        return err(500, "internal_error")

    return app


if __name__ == "__main__":
    c = load_config()
    create_app(c).run(host=c["api"]["host"], port=c["api"]["port"], threaded=True)
