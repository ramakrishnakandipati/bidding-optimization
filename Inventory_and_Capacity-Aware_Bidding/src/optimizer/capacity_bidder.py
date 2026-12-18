"""Vectorised shadow-price bid optimizer + operational guardrails (GPU batch / low-latency single)."""
from __future__ import annotations
import threading, time
import numpy as np
import pandas as pd
import torch

from ..utils.gpu_utils import OUT, get_device
from ..models.demand_shadow_price import ShadowPriceEngine, demand_matrix, sellout_prob
from ..models.parity_pcvr_xgb import ParityXGB
from ..models.monotonicity_net import MonotoneCVR, ctx_matrix, disadv_matrix

THROTTLE, SUPPRESS, BOOST, STANDARD = ("THROTTLE_CAPACITY_FULL", "SUPPRESS_PRICE_DISADVANTAGE",
                                       "BOOST_DISTRESSED_INVENTORY", "STANDARD_COMPETITIVE_BID")
ACTIONS = [THROTTLE, SUPPRESS, BOOST, STANDARD]


class OverrideStore:
    """Thread-safe circuit-breaker state fed by the inventory-alert webhook."""
    def __init__(self):
        self._lock = threading.Lock(); self._d: dict[tuple, dict] = {}

    def set(self, item_id, date_idx=None, mode="throttle", units=0, ttl_s=3600.0, reason=""):
        with self._lock:
            self._d[(int(item_id), None if date_idx is None else int(date_idx))] = {
                "mode": mode, "units": int(units), "expires": time.time() + ttl_s, "reason": reason, "created": time.time()}

    def clear(self, item_id=None):
        with self._lock:
            if item_id is None: self._d.clear()
            else:
                for k in [k for k in self._d if k[0] == int(item_id)]: self._d.pop(k)

    def active(self) -> list[dict]:
        now = time.time()
        with self._lock:
            for k in [k for k, v in self._d.items() if v["expires"] < now]: self._d.pop(k)
            return [{"item_id": k[0], "date_idx": k[1], **v} for k, v in self._d.items()]

    def __len__(self): return len(self.active())


class CapacityBidder:
    def __init__(self, cfg, shadow: ShadowPriceEngine, xgbm: ParityXGB, mono: MonotoneCVR, device=None):
        self.cfg = cfg; self.b = cfg["bidder"]; self.e = cfg["economics"]
        self.device = device or get_device(); self.cpu = torch.device("cpu")
        self.shadow, self.xgb, self.mono = shadow, xgbm, mono
        self.overrides = OverrideStore()
        self.static_pcvr = self.e["static_pcvr"]
        self._cpu_shadow = self._cpu_mono = None

    @classmethod
    def from_artifacts(cls, cfg):
        return cls(cfg, ShadowPriceEngine.load(cfg), ParityXGB.load(cfg), MonotoneCVR.load(cfg))

    def _cpu_models(self):
        if self._cpu_shadow is None:
            self._cpu_shadow = ShadowPriceEngine.load(self.cfg, device=self.cpu) if (OUT / "models" / "demand_shadow_price.pt").exists() else self._clone(self.shadow)
            self._cpu_mono = MonotoneCVR.load(self.cfg, device=self.cpu) if (OUT / "models" / "monotone_pcvr.pt").exists() else self._clone(self.mono)
        return self._cpu_shadow, self._cpu_mono

    def _clone(self, m):
        import copy
        c = copy.deepcopy(m); c.net = c.net.to(self.cpu); c.device = self.cpu; return c

    # ------------------------------------------------------------------ inputs
    @staticmethod
    def prepare(data) -> dict:
        """DataFrame | dict -> dict of 1-D numpy arrays with all derived parity/supply fields."""
        if isinstance(data, pd.DataFrame):
            d = {c: data[c].values for c in data.columns}
        else:
            d = {k: np.atleast_1d(np.asarray(v)) for k, v in data.items()}
        n = max(len(v) for v in d.values())
        d = {k: (np.repeat(v, n) if len(v) == 1 and n > 1 else v) for k, v in d.items()}
        d["total_capacity"] = d["total_capacity"].astype(float); d["remaining_units"] = d["remaining_units"].astype(float).copy()
        if "vertical" not in d: d["vertical"] = np.array(["hospitality_room"] * n)
        if "price_gap_pct" not in d:
            d["price_gap_pct"] = (d["self_price"] - d["lowest_competitor_price"]) / d["self_price"]
        if "is_price_leader" not in d: d["is_price_leader"] = (d["self_price"] <= d["lowest_competitor_price"]).astype(int)
        if "auction_price_rank" not in d:
            sec = d["second_lowest_price"] if "second_lowest_price" in d else d["lowest_competitor_price"]
            d["auction_price_rank"] = 1 + (d["self_price"] > d["lowest_competitor_price"]).astype(int) + (d["self_price"] > sec).astype(int)
        for c, v in (("pickup_last_7d", 0.0), ("historical_avg_pickup", 0.0), ("item_id", -1), ("expiry_date_idx", -1)):
            if c not in d: d[c] = np.full(n, v)
        return d

    def _apply_overrides(self, d: dict):
        n = len(d["remaining_units"]); force = np.zeros(n, bool)
        for o in self.overrides.active():
            m = d["item_id"] == o["item_id"]
            if o["date_idx"] is not None: m = m & (d["expiry_date_idx"] == o["date_idx"])
            if not m.any(): continue
            if o["mode"] == "throttle": force |= m
            else: d["remaining_units"] = np.where(m, np.maximum(d["remaining_units"] - o["units"], 0), d["remaining_units"])
        d["load_factor"] = 1 - d["remaining_units"] / d["total_capacity"]
        return force

    # ------------------------------------------------------------------- core
    def score_df(self, df, small: bool = False, static_pcvr=None) -> pd.DataFrame:
        b, e = self.b, self.e
        dev = self.cpu if small else self.device
        d = self.prepare(df); force = self._apply_overrides(d)
        shadow, mono = self._cpu_models() if small else (self.shadow, self.mono)
        with torch.no_grad():
            mu, alpha = shadow.predict_tensor(torch.tensor(demand_matrix(d), device=dev))
            cap = d["total_capacity"].astype(np.float64); rem = d["remaining_units"].astype(np.float64)
            safety = np.maximum(b["min_safety_stock"], np.ceil(b["safety_stock_frac"] * cap))
            p_sell = sellout_prob(mu, alpha, torch.tensor(rem, device=dev), torch.tensor(safety, device=dev)).cpu().numpy()
            ln = mono.predict_logit(torch.tensor(ctx_matrix(d), device=dev), torch.tensor(disadv_matrix(d), device=dev)).cpu().numpy().astype(np.float64)
        px = np.clip(self.xgb.predict("pcvr", d, small=small), 1e-6, 1 - 1e-6)
        pctr = self.xgb.predict("pctr", d, small=small)
        lx = np.log(px / (1 - px))
        adj_pcvr = 1 / (1 + np.exp(-0.5 * (lx + ln)))
        adj_pcvr = np.where(rem <= 0, 0.0, adj_pcvr)

        V = d["unit_net_margin"].astype(np.float64)
        V_inc = V * (1 - e["base_cannibalization"])
        lam = p_sell * V_inc * e["organic_value_ratio"]
        inc_margin = np.maximum(V_inc - lam, 0.0)
        gap = d["price_gap_pct"].astype(np.float64)
        psi = np.exp(-e["parity_decay"] * np.maximum(gap, 0.0))
        value_cpc = adj_pcvr * inc_margin * psi
        cap_cpc = b["max_cpc_frac_of_margin"] * adj_pcvr * V_inc
        opt_cpc = np.minimum(value_cpc, cap_cpc)

        spv = self.static_pcvr if static_pcvr is None else static_pcvr
        baseline = np.asarray(spv) * d["self_price"] / b["target_roas"]
        mkt = d["expected_cpc"] if "expected_cpc" in d else V * e["market_cpc_frac"]
        profit_click = adj_pcvr * inc_margin - mkt
        t = d["days_to_expiration"].astype(float); load = d["load_factor"].astype(float)

        hard = force | (rem <= safety)
        throttle = hard | (p_sell >= b["sellout_throttle_prob"])
        suppress = ~throttle & (gap > b["max_parity_loss_pct"]) & (profit_click < b["min_profit_threshold"])
        boost = (~throttle & ~suppress & (t <= b["distressed_days"]) & (load < b["target_load_factor"])
                 & (gap <= b["parity_tolerance_pct"]))
        urg = np.clip((1 - load / b["target_load_factor"]) * (1 - t / max(b["distressed_days"], 1)) * 1.0 + 0.0, 0, 1)
        mult = 1 + b["boost_min"] + (b["boost_max"] - b["boost_min"]) * np.clip(urg * 2, 0, 1)

        cpc = opt_cpc.copy()
        cpc = np.where(boost, np.minimum(opt_cpc * mult, cap_cpc), cpc)
        cpc = np.where(suppress, 0.0, cpc)
        cpc = np.where(throttle & ~hard, np.minimum(cpc, (1 + b["throttle_modifier"]) * baseline), cpc)
        cpc = np.where(hard, 0.0, cpc)
        action = np.select([throttle, suppress, boost], [THROTTLE, SUPPRESS, BOOST], STANDARD)
        mod = np.where(baseline > 0, cpc / np.maximum(baseline, 1e-9) - 1.0, 0.0) * 100.0
        return pd.DataFrame({
            "item_id": d["item_id"], "sellout_prob": p_sell, "shadow_price": lam, "incremental_margin": inc_margin,
            "pctr": pctr, "pcvr_xgb": px, "pcvr_net": 1 / (1 + np.exp(-ln)), "adj_pcvr": adj_pcvr, "psi_parity": psi,
            "optimal_cpc": cpc, "bid_per_impression": cpc * pctr, "static_roas_bid": baseline,
            "bid_modifier_pct": mod, "action": action, "safety_stock": safety, "expected_profit_per_click": profit_click,
        })

    # --------------------------------------------------------------- wrappers
    def score_single(self, item: dict) -> dict:
        r = self.score_df(item, small=True).iloc[0].to_dict()
        return {k: (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer,)) else v)) for k, v in r.items()}

    def score_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.score_df(df, small=False)
