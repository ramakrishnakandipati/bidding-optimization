"""Thread-safe GPU inference engine: Stage 1 valuation -> Stage 2 shading -> guardrails."""
from __future__ import annotations
import threading
from collections import deque
from typing import Any
import numpy as np
import pandas as pd
import torch

from src.data import features as F
from src.models.baselines import StaticSegmentBidder, truth_telling_bid
from src.models.bid_shader import ClearingPriceNet, GPUSurplusOptimizer
from src.models.dcnv2_esmm import DCNv2ESMM
from src.utils.gpu_utils import StageTimer, amp_ctx, get_device, gpu_telemetry
from src.utils.io_utils import data_dir, load_config, load_json, out_dir

DEFAULT_REQUEST: dict[str, Any] = {
    "user_recency_hours": 24.0, "site_search_count": 2, "searched_destination": "Miami", "nights_count": 3,
    "days_to_checkin": 30, "loyalty_tier": "None", "historical_booking_value": 0.0, "exchange": "OpenX",
    "publisher_domain": "pub00.example", "ad_slot_size": "300x250", "device_os": "iOS", "geo_region": "US-NE",
    "hour_of_day": 20, "is_weekend": 0, "creative_type": "DynamicRate", "discount_pct": 10,
}


class RTBEngine:
    _instance: "RTBEngine | None" = None
    _ilock = threading.Lock()

    @classmethod
    def get(cls) -> "RTBEngine":
        with cls._ilock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def __init__(self) -> None:
        self.cfg = load_config()
        self.device = get_device()
        self.lock = threading.Lock()
        mdir = out_dir("models")
        self.meta = load_json(mdir / "feature_metadata.json")
        self.kappa: float = self.meta["value_calibration"]
        self.ref_roas: float = self.meta["ref_roas"]
        ck = torch.load(mdir / "dcnv2_esmm_best.pt", map_location=self.device, weights_only=False)
        v = ck["cfg"]
        self.val_model = DCNv2ESMM(ck["cardinalities"], ck["n_cont"], v["embed_dim_max"], v["cross_layers"], v["cross_rank"],
                                   tuple(v["deep_hidden"]), v["dropout"]).to(self.device)
        self.val_model.load_state_dict(ck["state"]); self.val_model.eval()
        self.val_version = ck.get("version", "dcnv2_esmm")
        sk = torch.load(mdir / "bid_shader_best.pt", map_location=self.device, weights_only=False)
        self.shader_model = ClearingPriceNet(sk["cardinalities"], sk["n_cont"], tuple(sk["hidden"])).to(self.device)
        self.shader_model.load_state_dict(sk["state"]); self.shader_model.eval()
        self.shader_version = sk.get("version", "bid_shader")
        self.optimizer = GPUSurplusOptimizer(self.cfg["shading"]["grid_size"])
        self.lat = {k: deque(maxlen=5000) for k in ("feature_ms", "valuation_ms", "shading_ms", "total_ms")}
        self.n_requests = 0
        self._test_df: pd.DataFrame | None = None
        self._static: StaticSegmentBidder | None = None

    # ---------------------------------------------------------------- scoring
    def featurize(self, requests: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        cat, cont = F.encode_records(requests, self.meta, DEFAULT_REQUEST)
        return (torch.from_numpy(cat).to(self.device, non_blocking=True),
                torch.from_numpy(cont).to(self.device, non_blocking=True))

    # ---- GPU stages (shared by eager and CUDA-graph paths; scalars may be floats or 0-d tensors)
    def _stage1(self, cat, cont, troas):
        out = self.val_model(cat, cont)
        mu, sigma = self.shader_model(cat, cont)
        v = 1000.0 * out.pctcvr * out.value * self.kappa / troas
        return torch.stack([out.pctr, out.pcvr, out.pctcvr, out.value, v, mu, sigma], 1).float()

    def _stage2(self, s1, reserve, cap, alpha, pacing):
        v, mu, sigma = s1[:, 4], s1[:, 5], s1[:, 6]
        res = self.optimizer.shade(v, mu, sigma, reserve, cap, alpha)
        no_bid = v < reserve
        bid = torch.where(no_bid, torch.zeros_like(v), res.bid * pacing)
        win = torch.where(bid > 0, self.optimizer._F(bid.clamp_min(1e-6), mu, sigma), torch.zeros_like(v))
        return torch.stack([s1[:, 0], s1[:, 1], s1[:, 2], s1[:, 3], v, bid, win, (v - bid) * win,
                            res.q10, res.q50, res.q90, no_bid.float(), mu, sigma], 1)

    BUCKETS = (1, 32, 256, 1024, 2560, 5000)

    def _build_graph(self, B: int) -> dict[str, Any]:
        nc, nf = len(self.meta["cat_features"]), len(self.meta["cont_features"])
        st = {"cat": torch.zeros(B, nc, dtype=torch.long, device=self.device), "cont": torch.zeros(B, nf, device=self.device),
              "p1": torch.full((1,), 4.0, device=self.device), "p2": torch.tensor([0.5, 60.0, 1.0, 1.0], device=self.device)}
        def run1(): return self._stage1(st["cat"], st["cont"], st["p1"])  # noqa: E704
        def run2(): return self._stage2(st["s1"], st["p2"][0], st["p2"][1], st["p2"][2], st["p2"][3])  # noqa: E704
        with torch.inference_mode():
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    st["s1"] = run1(); run2()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(g1):
                st["s1"] = run1()
            with torch.cuda.graph(g2):
                st["out"] = run2()
        st["g1"], st["g2"] = g1, g2
        return st

    def _bucket(self, n: int) -> int | None:
        return next((b for b in self.BUCKETS if b >= n), None)

    def build_graphs(self) -> None:
        self.graphs: dict[int, dict[str, Any]] = {}
        if self.device.type != "cuda":
            return
        try:
            for B in self.BUCKETS:
                self.graphs[B] = self._build_graph(B)
        except Exception:  # fall back to eager if capture is unsupported
            self.graphs = {}

    def _run_graph(self, st, cat, cont, n, troas, reserve, cap, alpha, pacing, timer):
        st["cat"][:n].copy_(cat); st["cont"][:n].copy_(cont)
        st["p1"].fill_(troas)
        st["p2"].copy_(torch.tensor([reserve, cap, alpha, pacing]), non_blocking=True)
        timer.lap("feature_ms")
        st["g1"].replay(); timer.lap("valuation_ms")
        st["g2"].replay(); timer.lap("shading_ms")
        return st["out"][:n]

    @torch.inference_mode()
    def _run_eager(self, cat, cont, troas, reserve, cap, alpha, pacing, timer):
        with amp_ctx(cat.shape[0] >= 512):
            s1 = self._stage1(cat, cont, troas)
        timer.lap("valuation_ms")
        pack = self._stage2(s1, reserve, cap, alpha, pacing)
        timer.lap("shading_ms")
        return pack

    def score(self, requests: list[dict[str, Any]], target_roas: float | None = None, reserve_floor: float | None = None,
              max_cpm_cap: float | None = None, alpha: float | None = None, pacing_multiplier: float = 1.0,
              return_dist: bool = False) -> dict[str, Any]:
        b = self.cfg["bidding"]
        target_roas = target_roas or b["target_roas"]
        reserve = b["reserve_floor_cpm"] if reserve_floor is None else reserve_floor
        cap = b["max_cpm_cap"] if max_cpm_cap is None else max_cpm_cap
        alpha = b["alpha"] if alpha is None else alpha
        n = len(requests)
        with self.lock:
            timer = StageTimer(); timer.start()
            cat, cont = F.encode_records(requests, self.meta, DEFAULT_REQUEST)
            cat_t, cont_t = torch.from_numpy(cat), torch.from_numpy(cont)
            bucket = self._bucket(n)
            if getattr(self, "graphs", None) and bucket in self.graphs:
                pack_t = self._run_graph(self.graphs[bucket], cat_t.to(self.device), cont_t.to(self.device), n,
                                         target_roas, reserve, cap, alpha, pacing_multiplier, timer)
            else:
                cat_t, cont_t = cat_t.to(self.device), cont_t.to(self.device)
                timer.lap("feature_ms")
                pack_t = self._run_eager(cat_t, cont_t, target_roas, reserve, cap, alpha, pacing_multiplier, timer)
            pack = pack_t.cpu().numpy()
            timer.lap("copy_ms")
        lat = {k: timer.t[k] for k in ("feature_ms", "valuation_ms", "shading_ms")}
        lat["total_ms"] = sum(timer.t.values())
        for k in self.lat:
            self.lat[k].append(lat[k])
        self.n_requests += n
        cols = ["pctr", "pcvr", "pctcvr", "predicted_booking_value", "unshaded_cpm", "shaded_bid_cpm", "predicted_win_prob",
                "expected_surplus_cpm", "p10", "p50", "p90", "no_bid", "mu", "sigma"]
        d = {c: pack[:, i] for i, c in enumerate(cols)}
        d["shading_ratio_pct"] = np.where(d["unshaded_cpm"] > 0, 100.0 * (1 - d["shaded_bid_cpm"] / np.maximum(d["unshaded_cpm"], 1e-9)), 0.0)
        return {"n": n, "latency_ms": lat, "arrays": d, "target_roas": target_roas}

    @staticmethod
    def format_single(r: dict[str, Any], i: int = 0) -> dict[str, Any]:
        a = r["arrays"]
        f = lambda k: float(a[k][i])  # noqa: E731
        return {
            "pctr": f("pctr"), "pcvr": f("pcvr"), "pctcvr": f("pctcvr"), "predicted_booking_value": f("predicted_booking_value"),
            "unshaded_cpm": f("unshaded_cpm"), "shaded_bid_cpm": f("shaded_bid_cpm"), "shading_ratio_pct": f("shading_ratio_pct"),
            "expected_surplus_cpm": f("expected_surplus_cpm"), "predicted_win_prob": f("predicted_win_prob"),
            "no_bid": bool(a["no_bid"][i]),
            "clearing_price_quantiles": {"p10": f("p10"), "p50": f("p50"), "p90": f("p90")},
            "clearing_distribution": {"mu": f("mu"), "sigma": f("sigma")},
            "latency_breakdown_ms": {k: round(v, 3) for k, v in r["latency_ms"].items()},
        }

    # ------------------------------------------------------------ warmup / telemetry
    def warmup(self) -> None:
        self.build_graphs()
        for n in (1, 1, 8, 256, 1000):
            self.score([DEFAULT_REQUEST] * n)
        for k in self.lat:
            self.lat[k].clear()
        self.n_requests = 0

    def latency_percentiles(self) -> dict[str, Any]:
        out = {}
        for k, d in self.lat.items():
            a = np.array(d)
            out[k] = ({"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
                       "p99": float(np.percentile(a, 99)), "n": int(a.size)} if a.size else {"n": 0})
        return out

    def health(self) -> dict[str, Any]:
        return {"status": "ok", **gpu_telemetry(), "models": {"valuation": self.val_version, "shader": self.shader_version},
                "device_in_use": str(self.device)}

    # ------------------------------------------------------------ counterfactual replay
    def _load_test(self) -> pd.DataFrame:
        if self._test_df is None:
            df = pd.read_parquet(data_dir() / "rtb_logs.parquet")
            self._static = StaticSegmentBidder().fit(df[df.split == "train"])
            self._test_df = df[df.split == "test"].reset_index(drop=True)
        return self._test_df

    def simulate_auction(self, n: int = 1000, target_roas: float | None = None, reserve_floor: float | None = None,
                         max_cpm_cap: float | None = None, alpha: float | None = None, seed: int = 0) -> dict[str, Any]:
        test = self._load_test()
        sample = test.sample(min(n, len(test)), random_state=seed).reset_index(drop=True)
        b = self.cfg["bidding"]
        troas = target_roas or b["target_roas"]
        reserve = b["reserve_floor_cpm"] if reserve_floor is None else reserve_floor
        cap = b["max_cpm_cap"] if max_cpm_cap is None else max_cpm_cap
        al = b["alpha"] if alpha is None else alpha
        recs = sample[F.CAT_FEATURES + F.CONT_FEATURES].to_dict("records")
        r = self.score(recs, troas, reserve, cap, al)
        a = r["arrays"]
        bids = {
            "A_static_segment": np.clip(self._static.bid(sample), 0, cap),  # type: ignore[union-attr]
            "B_unshaded_dcnv2": truth_telling_bid(a["unshaded_cpm"], 0.0, cap) * (a["unshaded_cpm"] >= reserve),
            "C_dcnv2_bid_shading": a["shaded_bid_cpm"],
        }
        return {"n_impressions": len(sample), "target_roas": troas,
                "strategies": counterfactual_replay(sample, bids, self.kappa, self.ref_roas, troas)}


def counterfactual_replay(df: pd.DataFrame, bids: dict[str, np.ndarray], kappa: float, ref_roas: float,
                          target_roas: float) -> dict[str, dict[str, float]]:
    """First-price replay against the (simulated, known) true clearing prices.

    Win iff bid >= z; winner pays its own bid. Gross bookings = realized attributed bookings
    (converted * booking_value * kappa). Net surplus uses the true expected ROAS-discounted value."""
    z = df.gt_clearing_price.to_numpy()
    true_v = df.gt_value_cpm.to_numpy() * ref_roas / target_roas
    booked = df.converted.to_numpy() * df.booking_value.to_numpy() * kappa
    res = {}
    for name, bid in bids.items():
        bid = np.asarray(bid, dtype=np.float64)
        win = (bid >= z) & (bid > 0)
        spend = float(bid[win].sum() / 1000.0)
        gross = float(booked[win].sum())
        res[name] = {
            "win_rate": float(win.mean()), "total_spend": spend, "gross_bookings": gross,
            "realized_roas": float(gross / spend) if spend > 0 else 0.0,
            "net_surplus": float(((true_v - bid)[win]).sum() / 1000.0),
            "avg_winning_bid_cpm": float(bid[win].mean()) if win.any() else 0.0,
        }
    return res


PERSONAS: dict[str, dict[str, Any]] = {
    "High-Intent Last-Minute Miami Booker": {
        "user_recency_hours": 2.0, "site_search_count": 7, "searched_destination": "Miami", "nights_count": 4,
        "days_to_checkin": 6, "loyalty_tier": "Gold", "historical_booking_value": 1800.0, "exchange": "Magnite",
        "publisher_domain": "pub01.example", "ad_slot_size": "native", "device_os": "iOS", "geo_region": "US-NE",
        "hour_of_day": 20, "is_weekend": 0, "creative_type": "DynamicRate", "discount_pct": 15},
    "Casual Travel Blog Window Shopper": {
        "user_recency_hours": 300.0, "site_search_count": 1, "searched_destination": "Paris", "nights_count": 2,
        "days_to_checkin": 120, "loyalty_tier": "None", "historical_booking_value": 0.0, "exchange": "PubMatic",
        "publisher_domain": "pub17.example", "ad_slot_size": "320x50", "device_os": "Android", "geo_region": "EU-W",
        "hour_of_day": 3, "is_weekend": 1, "creative_type": "BrandAwareness", "discount_pct": 0},
    "Platinum Loyalty Luxury Suite Searcher": {
        "user_recency_hours": 6.0, "site_search_count": 6, "searched_destination": "Aspen", "nights_count": 7,
        "days_to_checkin": 21, "loyalty_tier": "Platinum", "historical_booking_value": 6500.0, "exchange": "IndexExchange",
        "publisher_domain": "pub02.example", "ad_slot_size": "300x250", "device_os": "Desktop", "geo_region": "US-W",
        "hour_of_day": 19, "is_weekend": 0, "creative_type": "LoyaltyPromo", "discount_pct": 10},
    "Low-Margin Off-Peak Prospect": {
        "user_recency_hours": 150.0, "site_search_count": 2, "searched_destination": "Las_Vegas", "nights_count": 1,
        "days_to_checkin": 75, "loyalty_tier": "Silver", "historical_booking_value": 300.0, "exchange": "OpenX",
        "publisher_domain": "pub05.example", "ad_slot_size": "728x90", "device_os": "Desktop", "geo_region": "MX",
        "hour_of_day": 10, "is_weekend": 0, "creative_type": "BeachfrontVideo", "discount_pct": 5},
}
