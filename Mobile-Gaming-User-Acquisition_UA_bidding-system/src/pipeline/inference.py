"""UAEngine: loads student + shader + calibrators; valuation, shading and auction simulation (shared by API/UI/eval).

Serving path: the whole valuate -> calibrate -> E[V] -> shade -> decide computation is tensor-only, so for small batches it is
captured once in a CUDA graph per bucket size and replayed (removes ~150 kernel-launch overheads per request).
"""
from __future__ import annotations

import threading

import numpy as np
import pandas as pd
import torch

from ..data.features import CAT_COLS, CONT_COLS, FeatureEncoder
from ..evaluation.auction_sim import run_auction
from ..models.bid_shader import CensoredSurvivalNet, lognormal_cdf, optimal_shaded_bid
from ..models.calibration import IsotonicCalibrator, LiveMultipliers, load_calibrator
from ..models.multitask_net import UAMultiTaskNet
from ..utils.device import amp_ctx, get_device, load_config, load_json, out_dir
from ..utils.logger import get_logger

log = get_logger("ua.engine")

OUT_KEYS = ["pctr", "pcti", "pipm", "p_pay", "pltv7", "pltv30", "whale_score", "ev", "shaded_bid_unpaced", "bid", "win_prob", "exp_surplus", "bid_ok"]
BUCKETS = (1, 8, 32, 128, 512)


def build_student(cfg: dict, cards: list[int]) -> UAMultiTaskNet:
    s = cfg["student"]
    return UAMultiTaskNet(cards, emb_dim=s["emb_dim"], cross_layers=s["cross_layers"], deep_dims=s["deep_dims"], expert_dim=s["expert_dim"],
                          n_shared=s["n_shared_experts"], n_task=s["n_task_experts"], id_dropout=0.0, dropout=s.get("dropout", 0.0))


def build_shader(cfg: dict, cards: list[int]) -> CensoredSurvivalNet:
    return CensoredSurvivalNet(cards, emb_dim=cfg["shader"]["emb_dim"], hidden=cfg["shader"]["hidden"])


class _GraphRunner:
    """CUDA-graph replay of the stacked serving path for a fixed batch size."""

    def __init__(self, engine: "UAEngine", bsz: int) -> None:
        dev = engine.device
        self.bsz = bsz
        self.cat = torch.zeros(bsz, len(CAT_COLS), dtype=torch.long, device=dev)
        self.cont = torch.zeros(bsz, len(CONT_COLS), device=dev)
        self.floor = torch.ones(bsz, device=dev)
        self.scal = torch.tensor([1.5, 1.0, 1.0, 1.0], device=dev)       # roas, lambda, pipm_mult, ltv_mult
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                engine._core_stacked(self.cat, self.cont, self.floor, self.scal)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = engine._core_stacked(self.cat, self.cont, self.floor, self.scal)

    def run(self, cat, cont, floor, roas, lam, pm, lm, n):
        self.cat.zero_(); self.cont.zero_(); self.floor.fill_(1.0)
        self.cat[:n].copy_(torch.from_numpy(cat), non_blocking=False)
        self.cont[:n].copy_(torch.from_numpy(cont))
        self.floor[:n].copy_(torch.from_numpy(floor))
        if n < self.bsz:                                   # pad with row 0 (valid ids)
            self.cat[n:] = self.cat[0]; self.cont[n:] = self.cont[0]; self.floor[n:] = self.floor[0]
        self.scal.copy_(torch.tensor([roas, lam, pm, lm]))
        self.graph.replay()
        return self.out[:, :n].cpu().numpy()


class UAEngine:
    def __init__(self, cfg: dict | None = None, device: torch.device | None = None, use_graphs: bool = True) -> None:
        self.cfg = cfg or load_config()
        self.device = device or get_device(self.cfg)
        self.amp = bool(self.cfg["cuda"].get("amp", True)) and self.device.type == "cuda"
        m = out_dir("models")
        self.encoder = FeatureEncoder.from_dict(load_json(m / "encoder.json"))
        cards = self.encoder.cardinalities
        ck = torch.load(m / "student_dcnv2_ple.pt", map_location=self.device)
        self.student = build_student(self.cfg, cards).to(self.device)
        self.student.load_state_dict(ck["state_dict"])
        self.student.eval()
        sk = torch.load(m / "bid_shader.pt", map_location=self.device)
        self.shader = build_shader(self.cfg, cards).to(self.device)
        self.shader.load_state_dict(sk["state_dict"])
        self.shader.eval()
        cal = load_json(m / "calibrators.json")
        self.cal_pipm = IsotonicCalibrator.from_dict(cal["pipm"]).to(self.device)
        self.cal_pay = load_calibrator(cal["pay30"]).to(self.device)
        self.cal_ltv = load_calibrator(cal["ltv30"]).to(self.device)
        self.meta = load_json(m / "model_meta.json")
        self.mult = LiveMultipliers()
        self.lock = threading.Lock()
        self._test: pd.DataFrame | None = None
        self.graphs: dict[int, _GraphRunner] = {}
        self.graph_enabled = False
        for p in list(self.student.parameters()) + list(self.shader.parameters()):
            p.requires_grad_(False)
        if use_graphs and self.device.type == "cuda":
            try:
                for b in BUCKETS:
                    self.graphs[b] = _GraphRunner(self, b)
                self.graph_enabled = True
            except Exception as e:                           # pragma: no cover - fall back to eager
                log.warning("CUDA graph capture failed (%s) -> eager serving path", e)
                self.graphs = {}
        self.warmup()

    # ------------------------------------------------------------------ pure-tensor core
    @torch.inference_mode()
    def _core(self, cat: torch.Tensor, cont: torch.Tensor, floor: torch.Tensor, scal: torch.Tensor, return_curve: bool = False) -> dict:
        """scal = [target_roas, pacing_lambda, live_pipm_mult, live_ltv_mult] as a tensor (graph-friendly)."""
        roas, lam, pm, lm = scal[0], scal[1], scal[2], scal[3]
        with amp_ctx(self.device, self.amp, cache=False):
            out = self.student(cat, cont)
            mu, sigma = self.shader(cat, cont)
        d = UAMultiTaskNet.decode(out)
        mu, sigma = mu.float(), sigma.float()
        pipm = (self.cal_pipm(d["pipm"]) * pm).clamp(1e-6, 0.999)
        pay30 = self.cal_pay(d["p_pay30"])
        pay7 = (d["p_pay7"] * pay30 / d["p_pay30"].clamp_min(1e-6)).clamp(max=1.0)
        raw30 = pay30 * d["cond_mean30"] + d["iaa30"]
        cal30 = self.cal_ltv(raw30)
        ratio = cal30 / raw30.clamp_min(1e-6)
        pltv30 = cal30 * lm
        pltv7 = (pay7 * d["cond_mean7"] + d["iaa7"]) * ratio * lm
        ev = pipm * pltv30 * 1000.0 / roas
        sh = optimal_shaded_bid(mu, sigma, ev, floor, self.cfg["shader"]["grid_points"], return_curve)
        bid = torch.minimum(lam * sh["bid"], ev)
        bid_ok = (bid >= floor) & (ev > floor) & (bid > 0)
        bid = torch.where(bid_ok, bid, torch.zeros_like(bid))
        wp = torch.where(bid_ok, lognormal_cdf(bid, mu, sigma), torch.zeros_like(bid))
        res = {"pctr": d["pctr"], "pcti": d["pcti"], "pipm": pipm, "p_pay": pay30, "pltv7": pltv7, "pltv30": pltv30, "whale_score": d["whale_score"],
               "ev": ev, "shaded_bid_unpaced": sh["bid"], "bid": bid, "win_prob": wp, "exp_surplus": (ev - bid) * wp, "bid_ok": bid_ok.float(),
               "clr_mu": mu, "clr_sigma": sigma}
        if return_curve:
            res.update({"grid": sh["grid"], "cdf": sh["cdf"], "surplus_curve": sh["surplus_curve"]})
        return res

    def _core_stacked(self, cat, cont, floor, scal) -> torch.Tensor:
        r = self._core(cat, cont, floor, scal)
        return torch.stack([r[k].float() for k in OUT_KEYS])

    def _scal(self, roas: float, lam: float, apply_live: bool = True) -> torch.Tensor:
        pm, lm = (self.mult.pipm, self.mult.ltv) if apply_live else (1.0, 1.0)
        return torch.tensor([roas, lam, pm, lm], device=self.device)

    # ------------------------------------------------------------------ batch (eager) valuation on tensors
    def valuate(self, cat, cont, floor, target_roas: float = 1.5, pacing_lambda: float = 1.0, apply_live: bool = True, return_curve: bool = False) -> dict:
        return self._core(cat, cont, floor, self._scal(target_roas, pacing_lambda, apply_live), return_curve)

    def valuate_df(self, df: pd.DataFrame, target_roas: float = 1.5, pacing_lambda: float = 1.0, apply_live: bool = False) -> dict:
        cat, cont = self.encoder.transform(df)
        c, k, f = (torch.as_tensor(cat, device=self.device), torch.as_tensor(cont, device=self.device),
                   torch.as_tensor(df["floor_price_ecpm"].to_numpy(np.float32), device=self.device))
        outs = [self.valuate(c[i:i + 32768], k[i:i + 32768], f[i:i + 32768], target_roas, pacing_lambda, apply_live) for i in range(0, len(df), 32768)]
        return {k_: torch.cat([o[k_] for o in outs]) for k_ in outs[0]}

    # ------------------------------------------------------------------ records (API) -> numpy dict
    def valuate_records(self, recs: list[dict], target_roas: float = 1.5, pacing_lambda: float = 1.0, return_curve: bool = False,
                        apply_live: bool = True) -> dict:
        """Dict-of-records valuation. Small batches replay a CUDA graph; returns tensors when return_curve else numpy arrays."""
        cat, cont = self.encoder.transform_records(recs)
        floor = np.array([float(r["floor_price_ecpm"]) for r in recs], dtype=np.float32)
        n = len(recs)
        if return_curve or not self.graph_enabled or n > BUCKETS[-1]:
            t = (torch.as_tensor(cat, device=self.device), torch.as_tensor(cont, device=self.device), torch.as_tensor(floor, device=self.device))
            r = self.valuate(*t, target_roas=target_roas, pacing_lambda=pacing_lambda, apply_live=apply_live, return_curve=return_curve)
            return r if return_curve else {k: r[k].float().cpu().numpy() for k in OUT_KEYS}
        b = next(x for x in BUCKETS if x >= n)
        pm, lm = (self.mult.pipm, self.mult.ltv) if apply_live else (1.0, 1.0)
        with self.lock:
            arr = self.graphs[b].run(cat, cont, floor, target_roas, pacing_lambda, pm, lm, n)
        return {k: arr[i] for i, k in enumerate(OUT_KEYS)}

    @torch.inference_mode()
    def trace(self, rec: dict, target_roas: float = 1.5, pacing_lambda: float = 1.0) -> dict:
        """Stage-by-stage values for one impression (raw model output -> calibrated -> E[V] -> shading -> final bid)."""
        cat, cont = self.encoder.transform_records([rec])
        c, k = torch.as_tensor(cat, device=self.device), torch.as_tensor(cont, device=self.device)
        floor = torch.tensor([float(rec["floor_price_ecpm"])], device=self.device)
        with amp_ctx(self.device, self.amp, cache=False):
            out = self.student(c, k)
            mu, sg = self.shader(c, k)
        d = UAMultiTaskNet.decode(out)
        mu, sg = mu.float(), sg.float()
        pm, lm = self.mult.pipm, self.mult.ltv
        pipm_cal = (self.cal_pipm(d["pipm"]) * pm).clamp(1e-6, 0.999)
        pay_cal = self.cal_pay(d["p_pay30"])
        raw30 = pay_cal * d["cond_mean30"] + d["iaa30"]
        pltv30 = self.cal_ltv(raw30) * lm
        ev = pipm_cal * pltv30 * 1000.0 / target_roas
        sh = optimal_shaded_bid(mu, sg, ev, floor, self.cfg["shader"]["grid_points"])
        bid = torch.minimum(pacing_lambda * sh["bid"], ev)
        ok = bool((bid >= floor) & (ev > floor) & (bid > 0))
        wp = float(lognormal_cdf(bid, mu, sg)[0]) if ok else 0.0
        f = lambda t: float(t[0])
        return {
            "stage2_student": {"pCTR": f(d["pctr"]), "pCTI": f(d["pcti"]), "pIPM_raw": f(d["pipm"]), "p_pay_D30_raw": f(d["p_pay30"]),
                               "cond_spend_mean_D30": f(d["cond_mean30"]), "pIAA_D30": f(d["iaa30"]), "p_pay_D7_raw": f(d["p_pay7"]), "whale_score": f(d["whale_score"])},
            "stage3_calibration": {"pIPM_calibrated": f(pipm_cal), "p_pay_D30_calibrated": f(pay_cal), "pLTV_D30_before": f(raw30), "pLTV_D30_calibrated": f(pltv30),
                                   "live_pipm_multiplier": pm, "live_ltv_multiplier": lm},
            "stage4_shading": {"expected_value_ecpm": f(ev), "floor_ecpm": float(floor[0]), "clearing_median_ecpm": float(torch.exp(mu)[0]), "clearing_sigma": f(sg),
                               "shaded_bid_ecpm": f(sh["bid"]), "win_prob_at_shaded": f(sh["win_prob"]), "expected_surplus_ecpm": f(sh["surplus"]),
                               "unshaded_win_prob": float(lognormal_cdf(ev, mu, sg)[0]), "unshaded_surplus_ecpm": 0.0},
            "stage5_pacing": {"pacing_lambda": pacing_lambda, "final_bid_ecpm": float(bid[0]) if ok else 0.0, "final_win_probability": wp,
                              "decision": "BID" if ok else "NO_BID"},
        }

    def warmup(self) -> None:
        recs = [{"publisher_bundle_id": "x", "creative_id": "x", "device_tier": "Mid-Range", "publisher_genre": "Puzzle", "ad_format": "Playable",
                 "os": "iOS", "skan_privacy_flag": 0, "connection_type": "Wi-Fi", "country_tier": 1, "hour_of_day": 12, "floor_price_ecpm": 5.0}]
        for _ in range(10):
            self.valuate_records(recs)

    # ------------------------------------------------------------------ simulation
    def test_frame(self) -> pd.DataFrame:
        if self._test is None:
            self._test = pd.read_parquet(out_dir("data") / "test_eval.parquet")
        return self._test

    def simulate(self, n: int | None = None, target_roas: float | None = None, budget_fraction: float | None = None,
                 seed: int = 0, apply_live: bool = True) -> dict:
        ac = self.cfg["auction"]
        roas = target_roas or ac["target_roas"]
        df = self.test_frame()
        if n and n < len(df):
            df = df.sample(n=n, random_state=seed)
        v = self.valuate_df(df, target_roas=roas, apply_live=apply_live)
        dev = self.device
        t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32), device=dev)
        revenue = t(df["installed"].to_numpy() * df["ltv_d30"].to_numpy())
        sim = {"ev": v["ev"], "shaded_bid": v["shaded_bid_unpaced"], "pipm": v["pipm"], "floor": t(df["floor_price_ecpm"]),
               "gt_clearing": t(df["gt_clearing_ecpm"]), "revenue": revenue,
               "is_whale_install": torch.as_tensor(((df["installed"] == 1) & (df["ltv_d30"] >= ac["whale_ltv_threshold"])).to_numpy(), device=dev),
               "hour": t(df["hour_of_day"]), "mean_ltv30": self.meta["mean_ltv30_installers"]}
        with self.lock:
            out = run_auction(sim, self.cfg, roas, budget_fraction, seed=seed)
        out["n_impressions"] = int(len(df))
        return out
