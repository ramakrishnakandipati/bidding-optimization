"""Production Flask REST API (flasgger/Swagger at /apidocs) on top of the GPU InferenceEngine.

Endpoints
    GET  /health               GPU status, device, model versions, uptime
    POST /api/v1/bid           Real-time bid: retrieve -> rank -> POAS max-CPM -> first-price shading
    POST /api/v1/feed/enrich   Margin tiers + normalised value multipliers (no raw COGS leaves the service)
    GET  /api/v1/metrics       Latest metrics + plot paths from output/
    GET  /api/v1/personas      Demo user personas
    POST /api/v1/simulate/budget   Budget-scaled counterfactual simulation
"""
from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from flasgger import Swagger
from flask import Flask, jsonify, request, send_from_directory

from ..evaluation.evaluator import simulate_budget
from ..features.feature_engineering import (CATEGORIES, USER_COLS, Scaler, ServingFeatureBuilder, expected_basket_margin, margin_tier)
from ..models.bid_shader import BidShader, expected_profit, max_profitable_cpm
from ..models.esmm_ple_ranker import load_esmm, predict_tensor
from ..retrieval.two_tower_gpu import TwoTowerRetriever
from ..utils.gpu_utils import ROOT, LatencyTimer, get_device, gpu_info, load_config, log_gpu_telemetry, out_dir, seed_everything
from ..utils.logger import LOG_DIR, append_jsonl, get_logger

log = get_logger("dpa.api", "api.log")
DEVICES = ["mobile", "desktop", "tablet"]
EXCHANGES = ["ex_alpha", "ex_beta", "ex_gamma"]
MODEL_VERSION = "dpa-profit-optimizer-1.0.0"


class ApiError(Exception):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.msg, self.status = msg, status


class InferenceEngine:
    """Loads all artifacts once; every request runs on the GPU-resident models."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        seed_everything()
        self.device = get_device(self.cfg)
        self.started = time.time()
        fdir, mdir = out_dir("features"), out_dir("models")
        self.skus = pd.read_parquet(fdir / "sku_features.parquet")
        self.users = pd.read_parquet(fdir / "user_features.parquet")
        self.skus_i = self.skus.set_index("sku_id", drop=False)
        self.scaler = Scaler.from_json(mdir / "scaler.json")
        self.fast = ServingFeatureBuilder(self.skus)
        self.retriever = TwoTowerRetriever.load(mdir, self.cfg, self.device, self.skus)
        self.esmm = load_esmm(mdir / "esmm_ple.pt", self.device)
        self.shader = BidShader.load(mdir / "bid_shader.json")
        self.latencies: list[float] = []
        self._lock = threading.Lock()
        self.personas = self._build_personas()
        self.warmup()
        log_gpu_telemetry("engine_ready", backend=self.retriever.backend)

    # ------------------------------------------------------------------ personas / profiles
    def _build_personas(self) -> dict:
        ctx = {"luxury_buyer": (1.0, 6, 2, "High-Intent Luxury Buyer"), "bargain_hunter": (3.0, 5, 3, "Bargain Hunter"),
               "frequent_returner": (2.0, 4, 1, "Frequent Returner"), "general": (4.0, 3, 1, "General Shopper")}
        out = {}
        for key, (rec, fr, ab, label) in ctx.items():
            d = self.users[self.users.persona == key]
            share = d[[f"u_view_share_{j}" for j in range(5)]].mean().values
            out[key] = {"label": label, "category_affinity": {c: round(float(s), 4) for c, s in zip(CATEGORIES, share)},
                        "avg_view_price": round(float(np.exp(d.u_avg_view_price_log.mean())), 2),
                        "hist_purchases": round(float(d.u_hist_purchases.mean()), 2),
                        "hist_return_rate": round(float(d.u_hist_return_rate.mean()), 4),
                        "preferred_device": "mobile", "recency_days": rec, "frequency_7d": fr, "cart_abandons_30d": ab}
        return out

    def _user_frame(self, prof: dict) -> pd.DataFrame:
        if prof.get("user_id") is not None:
            uid = int(prof["user_id"])
            if uid < 0 or uid >= len(self.users):
                raise ApiError(f"unknown user_id {uid}", 404)
            row = self.users.iloc[[uid]].copy()
        else:
            base = self.personas.get(prof.get("persona", "general"))
            if base is None:
                raise ApiError(f"unknown persona {prof.get('persona')}; use one of {list(self.personas)}")
            p = {**base, **{k: v for k, v in prof.items() if k not in ("persona",) and v is not None}}
            aff = p["category_affinity"]
            unknown = set(aff) - set(CATEGORIES)
            if unknown:
                raise ApiError(f"unknown categories in category_affinity: {sorted(unknown)}")
            share = np.array([float(aff.get(c, 0.0)) for c in CATEGORIES])
            if share.sum() <= 0:
                raise ApiError("category_affinity must have a positive sum")
            share = share / share.sum()
            dev = DEVICES.index(p.get("preferred_device", "mobile")) if p.get("preferred_device", "mobile") in DEVICES else 0
            if float(p["avg_view_price"]) <= 0:
                raise ApiError("avg_view_price must be > 0")
            data = {"user_id": -1, "u_avg_view_price_log": float(np.log(float(p["avg_view_price"]))),
                    "u_hist_purchases": float(p["hist_purchases"]), "u_hist_return_rate": float(p["hist_return_rate"]),
                    "u_pref_device": dev, "u_mean_freq": float(p["frequency_7d"]), "u_mean_abandons": float(p["cart_abandons_30d"]),
                    "dev_mobile": float(dev == 0), "dev_desktop": float(dev == 1), "dev_tablet": float(dev == 2)}
            data.update({f"u_view_share_{j}": float(share[j]) for j in range(5)})
            row = pd.DataFrame([data])
        return row.reset_index(drop=True)

    # ------------------------------------------------------------------ core bid path
    def bid(self, req: dict) -> dict:
        with self._lock:                      # one CUDA stream of work at a time keeps latency honest
            return self._bid(req)

    def _bid(self, req: dict) -> dict:
        t_total = LatencyTimer()
        with t_total:
            prof = req.get("user_profile") or {}
            ctx = req.get("auction_context") or {}
            strategy = req.get("strategy", "profit_aware")
            if strategy not in ("profit_aware", "standard_roas"):
                raise ApiError("strategy must be 'profit_aware' or 'standard_roas'")
            top_k = int(req.get("top_k", self.cfg["bidding"]["carousel_k"]))
            if not 1 <= top_k <= 20:
                raise ApiError("top_k must be in [1, 20]")
            floor = float(ctx.get("floor_cpm", 8.0))
            target_poas = float(ctx.get("target_poas", self.cfg["business"]["target_poas"]))
            if floor < 0 or target_poas <= 0:
                raise ApiError("floor_cpm must be >= 0 and target_poas > 0")
            base_p = {} if prof.get("user_id") is not None else self.personas.get(prof.get("persona", "general"), {})
            pf = {**base_p, **{k: v for k, v in prof.items() if v is not None}}
            device = ctx.get("device", pf.get("preferred_device", "mobile"))
            exchange = ctx.get("exchange", "ex_alpha")
            if device not in DEVICES or exchange not in EXCHANGES:
                raise ApiError(f"device must be in {DEVICES} and exchange in {EXCHANGES}")
            u = self._user_frame(prof)
            row = u.iloc[0]
            k_ret = self.cfg["retrieval"]["top_k"]

            with LatencyTimer() as t_ret:
                ux = self.retriever._user_x(u)
                idx, rscore = self.retriever.retrieve_from_x(ux, k_ret, apply_filters="full" if strategy == "profit_aware" else "stock")
                idx = idx.squeeze(0).cpu().numpy()
                rscore = rscore.squeeze(0).cpu().numpy()
            keep = np.isfinite(rscore)
            idx = idx[keep]
            if len(idx) == 0:
                raise ApiError("no candidates passed business filters", 422)
            sku_ids = self.retriever.sku_ids[idx]

            with LatencyTimer() as t_rank:
                ctx_row = {"floor_cpm": floor, "recency_days": float(self._default(pf, "recency_days", 2.0)),
                           "frequency_7d": float(self._default(pf, "frequency_7d", float(row["u_mean_freq"]))),
                           "cart_abandons_30d": float(self._default(pf, "cart_abandons_30d", float(row["u_mean_abandons"]))),
                           "hour": int(ctx.get("hour", 20)), "dow": int(ctx.get("dow", 2)),
                           "device": DEVICES.index(device), "exchange": EXCHANGES.index(exchange)}
                X = self.fast.build(np.asarray(sku_ids, dtype=int), {c: float(row[c]) for c in USER_COLS}, ctx_row)
                xt = torch.from_numpy(self.scaler.transform_np(X)).to(self.device)
                p = {k: v.cpu().numpy() for k, v in predict_tensor(self.esmm, xt).items()}
            price = self.skus_i.retail_price.loc[sku_ids].values
            rev_cpm = 1000.0 * p["pctcvr"] * price
            ep = expected_profit(p["pctcvr"], p["margin"])

            with LatencyTimer() as t_bid:
                if strategy == "profit_aware":
                    order = np.argsort(-ep)
                    lead = order[0]
                    max_cpm = float(max_profitable_cpm(ep[lead], target_poas)) if ep[lead] > self.cfg["bidding"]["min_expected_profit"] else 0.0
                    b, w, s = self.shader.shade(np.array([max_cpm]), np.array([float(ep[lead]) * 1000.0]), np.array([floor]), np.array([EXCHANGES.index(exchange)]),
                                                np.array([p["pctcvr"][lead]]), np.array([price[lead]]), self.device)
                    bid_cpm, win_p, surplus = float(b[0]), float(w[0]), float(s[0])
                    decision = "BID" if (surplus > 0 and bid_cpm >= floor and max_cpm > floor) else "NO_BID"
                    reason = ("ok" if decision == "BID" else
                              "expected profit <= 0" if max_cpm == 0 else "max profitable CPM below floor / no positive surplus")
                else:
                    order = np.argsort(-(p["pctcvr"] * price))
                    lead = order[0]
                    max_cpm = float(rev_cpm[lead] / self.cfg["business"]["roas_target"])
                    bid_cpm = float(min(max_cpm, self.shader.cap))
                    win_p = float(self.shader.win_prob(np.array([bid_cpm]), np.array([EXCHANGES.index(exchange)]), np.array([p["pctcvr"][lead]]), np.array([price[lead]]), np.array([floor]))[0])
                    surplus = float("nan")
                    decision = "BID" if bid_cpm >= floor else "NO_BID"
                    reason = "ok (revenue-ROAS bid, unshaded)" if decision == "BID" else "bid below floor"
            top = order[:top_k]
            carousel = []
            for r, i in enumerate(top, 1):
                sku = self.skus_i.loc[sku_ids[i]]
                carousel.append({
                    "rank": r, "sku_id": int(sku_ids[i]), "name": f"{sku.category} item #{int(sku_ids[i])}", "category": sku.category,
                    "segment": sku.archetype, "retail_price": float(sku.retail_price), "pCTR": float(p["pctr"][i]), "pCVR": float(p["pcvr"][i]),
                    "pCTCVR": float(p["pctcvr"][i]), "pReturn": float(p["pret"][i]), "Net_Margin": float(p["margin"][i]),
                    "expected_profit": float(ep[i]), "revenue_score": float(p["pctcvr"][i] * price[i]), "margin_tier": sku.margin_tier})
        latency = t_total.ms
        out = {"request_id": str(uuid.uuid4())[:8], "strategy": strategy, "bid_decision": decision, "reason": reason,
               "Shaded_Bid_CPM": round(bid_cpm, 4) if decision == "BID" else 0.0, "max_profitable_cpm": round(max_cpm, 4),
               "win_probability": round(win_p, 4), "target_poas": target_poas, "floor_cpm": floor, "carousel": carousel,
               "retrieval_backend": self.retriever.backend, "candidates_retrieved": int(len(sku_ids)),
               "inference_latency_ms": round(latency, 3),
               "latency_breakdown_ms": {"retrieval": round(t_ret.ms, 3), "ranking": round(t_rank.ms, 3), "bidding": round(t_bid.ms, 3)},
               "sla_ms": self.cfg["api"]["sla_ms"], "sla_met": bool(latency <= self.cfg["api"]["sla_ms"])}
        if req.get("trace"):
            out["trace"] = self._trace(strategy, ux, idx, rscore[keep], sku_ids, p, price, rev_cpm, ep, floor, max_cpm, bid_cpm, win_p,
                                       decision, lead, exchange, prof)
        self.latencies.append(latency)
        self.latencies = self.latencies[-5000:]
        append_jsonl(LOG_DIR / "api_telemetry.jsonl", {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "request_id": out["request_id"],
                                                        "strategy": strategy, "decision": decision, "latency_ms": out["inference_latency_ms"],
                                                        "breakdown": out["latency_breakdown_ms"], "sla_met": out["sla_met"]})
        return out

    def _trace(self, strategy, ux, idx, rscore, sku_ids, p, price, rev_cpm, ep, floor, max_cpm, bid_cpm, win_p, decision, lead,
               exchange, prof) -> dict:
        """Stage-by-stage explanation of one bid request (used by the end-to-end flow view)."""
        sk = self.skus_i
        b = self.cfg["business"]

        def row(i):
            r = sk.loc[int(sku_ids[i])]
            return {"sku_id": int(sku_ids[i]), "category": r.category, "segment": r.archetype, "price": float(r.retail_price),
                    "net_margin_pct": float(r.net_margin_pct), "retrieval_score": float(rscore[i])}

        # what the filters removed: same user, unfiltered top-k
        idx_u, _ = self.retriever.retrieve_from_x(ux, self.cfg["retrieval"]["top_k"], apply_filters="none")
        raw_ids = self.retriever.sku_ids[idx_u.squeeze(0).cpu().numpy()]
        dropped = []
        for sid in raw_ids:
            r = sk.loc[int(sid)]
            why = "out of stock" if r.stock_qty < b["min_stock"] else ("net margin below floor" if r.net_margin_pct < b["min_net_margin_floor"] else None)
            if why:
                dropped.append({"sku_id": int(sid), "reason": why, "segment": r.archetype, "price": float(r.retail_price),
                                "net_margin_pct": float(r.net_margin_pct)})
        n = len(sku_ids)

        def rank_row(i):
            r = sk.loc[int(sku_ids[i])]
            return {"sku_id": int(sku_ids[i]), "segment": r.archetype, "price": float(r.retail_price), "pCTR": float(p["pctr"][i]),
                    "pCVR": float(p["pcvr"][i]), "pReturn": float(p["pret"][i]), "Net_Margin": float(p["margin"][i]),
                    "revenue_score": float(p["pctcvr"][i] * price[i]), "expected_profit": float(ep[i])}

        by_rev = np.argsort(-(p["pctcvr"] * price))[:5]
        by_ep = np.argsort(-ep)[:5]
        ex = EXCHANGES.index(exchange)
        hi = max(max_cpm, floor * 1.5, 1.0)
        grid = np.linspace(max(floor, 0.5), hi, 40)
        w = self.shader.win_prob(grid, np.full(40, ex), np.full(40, p["pctcvr"][lead]), np.full(40, price[lead]), np.full(40, floor))
        value = float(ep[lead]) * 1000.0
        return {
            "retrieval": {"backend": self.retriever.backend, "k": int(self.cfg["retrieval"]["top_k"]), "returned_after_filters": int(n),
                          "dropped_by_filters": len(dropped), "dropped_examples": dropped[:4], "top": [row(i) for i in range(min(5, n))]},
            "ranking": {"top_by_revenue": [rank_row(i) for i in by_rev], "top_by_profit": [rank_row(i) for i in by_ep],
                        "top3_overlap": int(len(set(by_rev[:3]) & set(by_ep[:3])))},
            "bidding": {"lead_sku": int(sku_ids[lead]), "expected_profit": float(ep[lead]), "profit_cpm_value": value, "max_cpm": float(max_cpm),
                        "shaded_bid": float(bid_cpm), "win_probability": float(win_p), "decision": decision,
                        "curve": [{"bid": float(g), "win_prob": float(wi), "surplus": float((value - g) * wi)} for g, wi in zip(grid, w)]}}

    @staticmethod
    def _default(prof: dict, key: str, default: float) -> float:
        v = prof.get(key)
        return default if v is None else float(v)

    def warmup(self, n: int = 5) -> None:
        for _ in range(n):
            self.bid({"user_profile": {"persona": "general"}, "auction_context": {"floor_cpm": 5.0}, "strategy": "profit_aware"})
        self.latencies.clear()

    def latency_stats(self) -> dict:
        if not self.latencies:
            return {"n": 0}
        a = np.array(self.latencies)
        return {"n": int(len(a)), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()),
                "sla_ms": self.cfg["api"]["sla_ms"], "sla_met_frac": float((a <= self.cfg["api"]["sla_ms"]).mean())}

    # ------------------------------------------------------------------ feed enrichment
    def enrich_feed(self, payload: dict) -> dict:
        items = payload.get("skus")
        if not isinstance(items, list) or not items:
            raise ApiError("'skus' must be a non-empty list")
        if len(items) > 20000:
            raise ApiError("feed too large (max 20000 skus per call)", 413)
        platform = payload.get("platform", "meta")
        if platform not in ("meta", "google"):
            raise ApiError("platform must be 'meta' or 'google'")
        secret = self.cfg["api"]["feed_secret"].encode()
        tiers = self.cfg["business"]["margin_tiers"]
        cap = self.cfg["business"]["halo_attach_profit_cap"]
        rows = []
        for it in items:
            try:
                price, cogs = float(it["price"]), float(it["cogs"])
            except (KeyError, TypeError, ValueError):
                raise ApiError("each sku needs numeric 'price' and 'cogs'")
            if price <= 0 or cogs < 0:
                raise ApiError("price must be > 0 and cogs >= 0")
            ship = float(it.get("shipping_cost", 0.0))
            ret = float(it.get("return_rate", 0.08))
            halo = float(it.get("halo_multiplier", 1.0))
            net = price - cogs - ship - price * ret
            ebm = float(expected_basket_margin(price, cogs, ship, ret, halo, cap))
            rows.append((it, price, net, ebm))
        ref = float(np.median([r[3] for r in rows if r[3] > 0]) or 1.0)
        out = []
        for it, price, net, ebm in rows:
            sid = str(it.get("sku_id", it.get("id", "")))
            sku_hash = hmac.new(secret, sid.encode(), hashlib.sha256).hexdigest()[:20]
            mult = float(np.clip(ebm / ref, 0.0, 3.0))
            tier = margin_tier(net / price, tiers)
            sig = hmac.new(secret, f"{sku_hash}|{mult:.4f}|{tier}".encode(), hashlib.sha256).hexdigest()[:24]
            rec = {"sku_id": sid, "hashed_sku_id": sku_hash, "custom_label_0": tier, "value_multiplier": round(mult, 4),
                   "value_signature": sig, "price": price}
            if platform == "meta":
                rec["capi_custom_data"] = {"content_ids": [sku_hash], "content_type": "product", "currency": it.get("currency", "USD"),
                                           "value": round(mult * 100.0, 2), "custom_label_0": tier}
            else:
                rec["enhanced_conversion"] = {"conversion_action": "purchase", "conversion_value": round(mult * 100.0, 2),
                                              "currency_code": it.get("currency", "USD"), "item_id": sku_hash, "custom_label_0": tier}
            out.append(rec)
        tier_counts = pd.Series([o["custom_label_0"] for o in out]).value_counts().to_dict()
        return {"platform": platform, "n_skus": len(out), "tier_counts": tier_counts, "value_unit": "index (100 = feed-median expected basket margin)",
                "note": "raw COGS, shipping and margin dollars are never returned; multipliers are normalised to the feed median",
                "skus": out}

    # ------------------------------------------------------------------ metrics / sim
    def metrics(self) -> dict:
        base = ROOT / "output"
        res: dict = {}
        for key, rel in [("model_metrics", "metrics/model_metrics.json"), ("auction_simulation", "metrics/auction_simulation.json"),
                         ("latency_benchmark", "metrics/latency_benchmark.json"), ("retrieval", "metrics/retrieval_metrics.json"),
                         ("pipeline", "metrics/pipeline_summary.json")]:
            p = base / rel
            res[key] = json.loads(p.read_text()) if p.exists() else None
        res["plots"] = sorted(str(p.relative_to(base)).replace("\\", "/") for p in (base / "plots").glob("*.png")) if (base / "plots").exists() else []
        res["feature_plots"] = sorted(str(p.relative_to(base)).replace("\\", "/") for p in (base / "features").glob("*.png")) if (base / "features").exists() else []
        res["live_latency"] = self.latency_stats()
        return res

    def simulate(self, budget: float) -> dict:
        p = ROOT / "output" / "metrics" / "auction_simulation.csv"
        if not p.exists():
            raise ApiError("run scripts/run_pipeline.py first (auction_simulation.csv missing)", 503)
        if not hasattr(self, "_sim_cache"):
            long = pd.read_csv(p)
            self._sim_cache = {k: g.reset_index(drop=True) for k, g in long.groupby("policy")}
        lo, hi = self.cfg["evaluation"]["budget_min"], self.cfg["evaluation"]["budget_max"]
        if not lo <= budget <= hi:
            raise ApiError(f"budget must be in [{lo}, {hi}]")
        return simulate_budget(self._sim_cache, budget)

    def health(self) -> dict:
        g = gpu_info()
        return {"status": "ok", "gpu": g, "cuda_device": g.get("device"), "inference_device": str(self.device),
                "retrieval_backend": self.retriever.backend,
                "models": {"ranker": "ESMM-PLE (4 tasks)", "retriever": "Two-Tower", "bid_shader": "censored log-normal win-rate",
                           "version": MODEL_VERSION},
                "uptime_seconds": round(time.time() - self.started, 1), "latency": self.latency_stats()}


def create_app(engine: InferenceEngine | None = None) -> Flask:
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    app.config["SWAGGER"] = {"title": "DPA Profit Optimizer API", "uiversion": 3, "version": "1.0.0",
                             "description": "Margin-aware Dynamic Product Ads bidding (GPU).", "auth": "{}"}
    Swagger(app, template={"info": {"title": "DPA Profit Optimizer API", "version": "1.0.0",
                                    "description": "Expected-net-contribution-margin bidding for e-commerce DPA."}})
    app.extensions["engine"] = engine or InferenceEngine()

    def eng() -> InferenceEngine:
        return app.extensions["engine"]

    @app.errorhandler(ApiError)
    def _api_err(e: ApiError):
        return jsonify({"error": e.msg}), e.status

    @app.errorhandler(404)
    def _nf(e):
        return jsonify({"error": "not found"}), 404

    @app.errorhandler(Exception)
    def _any(e):
        log.exception("unhandled error")
        return jsonify({"error": f"internal error: {type(e).__name__}"}), 500

    @app.get("/health")
    def health():
        """Service health, GPU status and model versions.
        ---
        tags: [System]
        responses:
          200:
            description: GPU status, CUDA device name, loaded model versions, uptime
        """
        return jsonify(eng().health())

    @app.post("/api/v1/bid")
    def bid():
        """Real-time bid request (profit-aware vs standard ROAS DPA).
        ---
        tags: [Bidding]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              properties:
                user_profile:
                  type: object
                  description: "Either {user_id} or a persona (luxury_buyer, bargain_hunter, frequent_returner, general) with optional overrides"
                  example: {persona: luxury_buyer}
                auction_context:
                  type: object
                  example: {floor_cpm: 8.0, target_poas: 3.0, device: mobile, exchange: ex_alpha}
                strategy:
                  type: string
                  enum: [profit_aware, standard_roas]
                  example: profit_aware
                top_k:
                  type: integer
                  example: 3
        responses:
          200:
            description: Ranked carousel, shaded bid, BID / NO_BID decision and latency in ms
          400:
            description: Invalid request
        """
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ApiError("JSON object body required")
        return jsonify(eng().bid(body))

    @app.post("/api/v1/feed/enrich")
    def feed_enrich():
        """Catalog feed enrichment for Meta CAPI / Google Enhanced Conversions.
        ---
        tags: [Feeds]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              properties:
                platform: {type: string, enum: [meta, google], example: meta}
                skus:
                  type: array
                  items:
                    type: object
                  example: [{sku_id: "A1", price: 129.0, cogs: 40.0, shipping_cost: 8.0, return_rate: 0.06, halo_multiplier: 1.1}]
        responses:
          200:
            description: Margin tiers (custom_label_0) and normalised value multipliers; raw COGS is never returned
        """
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ApiError("JSON object body required")
        return jsonify(eng().enrich_feed(body))

    @app.get("/api/v1/metrics")
    def metrics():
        """Latest model metrics, simulation results and plot paths.
        ---
        tags: [System]
        responses:
          200:
            description: Metrics JSON plus plot file paths
        """
        return jsonify(eng().metrics())

    @app.get("/api/v1/personas")
    def personas():
        """Demo user personas.
        ---
        tags: [Bidding]
        responses:
          200:
            description: Persona profiles usable as user_profile
        """
        return jsonify(eng().personas)

    @app.post("/api/v1/simulate/budget")
    def simulate():
        """Budget-scaled counterfactual simulation (Standard vs Profit-aware).
        ---
        tags: [Evaluation]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                budget: {type: number, example: 100000}
        responses:
          200:
            description: Net profit, revenue, return write-offs and POAS per policy
        """
        body = request.get_json(silent=True) or {}
        try:
            budget = float(body.get("budget", 100000))
        except (TypeError, ValueError):
            raise ApiError("budget must be numeric")
        return jsonify({"budget": budget, "results": eng().simulate(budget)})

    @app.get("/output/<path:rel>")
    def serve_output(rel: str):
        """Serve saved plots / metrics.
        ---
        tags: [System]
        parameters:
          - {in: path, name: rel, type: string, required: true}
        responses:
          200: {description: file}
        """
        base = (ROOT / "output").resolve()
        target = (base / rel).resolve()
        if base not in target.parents or target.suffix.lower() not in (".png", ".json", ".csv"):
            raise ApiError("not found", 404)
        return send_from_directory(base, rel)

    return app


def benchmark(n: int = 300) -> dict:
    """Latency benchmark of the full bid path (run in a fresh process for clean timings)."""
    cfg = load_config()
    eng = InferenceEngine(cfg)
    info = gpu_info()
    lat: dict = {}
    for strat in ["profit_aware", "standard_roas"]:
        vals = []
        for i in range(n):
            persona = ["luxury_buyer", "bargain_hunter", "frequent_returner", "general"][i % 4]
            r = eng.bid({"user_profile": {"persona": persona}, "auction_context": {"floor_cpm": float(5 + i % 10)}, "strategy": strat})
            vals.append(r["inference_latency_ms"])
        a = np.array(vals)
        lat[strat] = {"n": len(a), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                      "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "sla_ms": cfg["api"]["sla_ms"],
                      "sla_met_frac": float((a <= cfg["api"]["sla_ms"]).mean())}
        log.info("latency[%s] %s", strat, lat[strat])
    lat["device"] = info.get("device")
    lat["gpu_memory"] = info
    with open(out_dir("metrics") / "latency_benchmark.json", "w") as f:
        json.dump(lat, f, indent=2)
    log_gpu_telemetry("latency_benchmark_done", latency=lat["profit_aware"])
    return lat


def main() -> None:
    import sys
    if "--benchmark" in sys.argv:
        benchmark()
        return
    cfg = load_config()
    app = create_app()
    app.run(host=cfg["api"]["host"], port=cfg["api"]["port"], threaded=True, debug=False)


if __name__ == "__main__":
    main()
