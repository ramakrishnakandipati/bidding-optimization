"""Shared inference facade used by the Flask API, the Streamlit UI and scripts."""
from __future__ import annotations

import json
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from ..data.feature_engineering import FeatureTransformer
from ..models.gbdt_hurdle import XGBHurdle
from ..models.trainer import TorchHurdle
from ..utils.device import ROOT, get_device, gpu_memory, load_config, out_dir, xgb_device
from .oci_formatter import OCIFormatter
from .vbb_engine import VBBEngine, VBBParams

warnings.filterwarnings("ignore", message=".*mismatched devices.*")


class ScoringService:
    def __init__(self, cfg: dict | None = None, serving: str | None = None):
        self.cfg = cfg or load_config()
        md = out_dir(self.cfg, "models")
        self.device = get_device(self.cfg["gpu"]["prefer_cuda"])
        self.ft = FeatureTransformer.load(md / "feature_transformer.joblib")
        self.models = {"pytorch": TorchHurdle.load(self.cfg, md / "pytorch_multitask.pt", self.device),
                       "xgboost": XGBHurdle.load(md / "xgboost_hurdle.joblib")}
        self.models["xgboost"].set_device(xgb_device(self.device))
        self.manifest = json.loads((md / "manifest.json").read_text())
        self.serving = serving or self.manifest["serving_model"]
        self.params = VBBParams.from_config(self.cfg)
        self.engine = VBBEngine(self.params)
        self.engine.fitted_cap = self.manifest.get("p99_cap")
        self.oci = OCIFormatter(self.cfg)
        # All GPU inference runs on ONE dedicated thread: XGBoost/CUDA contexts are thread-sensitive
        # (a request on a fresh Flask worker thread hard-crashed the process) and this serialises GPU access.
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-infer")

    # ---- model outputs
    def predict(self, df: pd.DataFrame, model: str | None = None) -> dict:
        return self._pool.submit(self._predict, df, model).result()

    def _predict(self, df: pd.DataFrame, model: str | None = None) -> dict:
        m = self.models[model or self.serving]
        X = self.ft.transform(df) if m.name == "pytorch" else self.ft.tabular(df)
        return m.predict(X)

    def score(self, df: pd.DataFrame, model: str | None = None, engine: VBBEngine | None = None,
              bucketing: bool | None = None) -> pd.DataFrame:
        """Return df copy with predictions and the full VBB decomposition."""
        pr = self.predict(df, model)
        eng = engine or self.engine
        v = eng.value(df["gross_value"].to_numpy(), df["tier_margin_rate"].to_numpy(),
                      df["variable_fulfillment_cost"].to_numpy(), pr["p_cancel"], pr["p_repeat"], pr["e_margin"],
                      bucketing)
        out = df.copy()
        for k in ("p_cancel", "p_repeat", "e_margin"):
            out[k] = pr[k]
        for k in ("gross_margin", "immediate_net_margin", "cancel_haircut", "predicted_pltv_net", "v_raw", "v_bid",
                  "clamped", "floored", "capped"):
            out[k] = v[k]
        if "bucket" in v:
            out["bucket"] = v["bucket"]
        return out

    def health(self) -> dict:
        return {"status": "ok", "device": str(self.device), "gpu": gpu_memory(self.device),
                "serving_model": self.serving, "models_loaded": list(self.models),
                "model_version": self.manifest.get("version"), "trained_at": self.manifest.get("trained_at")}
