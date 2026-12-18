"""Train all models on GPU, fit calibrators, write model_registry.json."""
import json
import time
from pathlib import Path
import joblib
import numpy as np

from ..data.ghost_ad_generator import FEATURES, load_splits
from ..evaluation.uplift_metrics import qini_coefficient
from ..utils.config import load_config, out_dir
from ..utils.device import get_device, seed_everything, vram_info
from ..utils.logger import get_logger, jsonl_append
from .calibrator import BaselineModels, CATECalibrator
from .meta_learners import XLearnerCUDA, DRLearnerCUDA
from .neural_uplift import DragonNetCUDA


def _n_params_xgb(m):
    try:
        return int(len(m.get_booster().get_dump()))
    except Exception:
        return None


def train_all(cfg=None, splits=None, models_dir=None):
    cfg = cfg or load_config()
    log = get_logger("train")
    seed_everything(cfg["seed"])
    dev = get_device(log)
    splits = splits or load_splits(cfg)
    d = Path(models_dir) if models_dir else out_dir(cfg, "models")
    d.mkdir(parents=True, exist_ok=True)
    tr, va = splits["train"], splits["val"]
    (out_dir(cfg, "logs") / "training_history.jsonl").write_text("", encoding="utf-8")  # fresh history per run
    log.info(f"Train {tr.shape} Val {va.shape} features={len(FEATURES)}")
    registry = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "device": str(dev), "features": FEATURES,
                "models": {}, "calibrators": {}}

    val_qini = {}
    # baseline pCVR + organic mu0 (T=0 holdout)
    t0 = time.time()
    base = BaselineModels(cfg, FEATURES).fit(tr)
    registry["baseline"] = {"file": "baseline_organic_pcvr.joblib", "train_seconds": round(time.time() - t0, 2),
                            "device": "cuda" if dev.type == "cuda" else "cpu"}
    base.save(d)
    log.info(f"Baseline pCVR/organic models trained in {time.time() - t0:.1f}s")
    jsonl_append("training_history.jsonl", {"model": "baseline", "event": "trained", "seconds": registry["baseline"]["train_seconds"]})

    for cls in (XLearnerCUDA, DRLearnerCUDA):
        t0 = time.time()
        m = cls(cfg, FEATURES).fit(tr)
        sec = time.time() - t0
        files = m.save(d)
        tau_v = m.predict_tau(va)
        val_qini[m.name] = qini_coefficient(tau_v, va.treatment.values, va.converted.values)
        registry["models"][m.name] = {"main_file": Path(files[0]).name, "files": [Path(f).name for f in files],
                                      "train_seconds": round(sec, 2), "device": "cuda" if dev.type == "cuda" else "cpu",
                                      "n_trees_or_params": _n_params_xgb(getattr(m, "final", None)) if m.name == "dr_learner" else None,
                                      "val_qini": val_qini[m.name]}
        cal = CATECalibrator(assumed_win_rate=cfg["bidding"].get("assumed_win_rate", 1.0)).fit(tau_v, va.treatment.values, va.converted.values)
        cal.save(d); joblib.dump(cal, d / f"calibrator_{m.name}.joblib")
        registry["calibrators"][m.name] = f"calibrator_{m.name}.joblib"
        jsonl_append("training_history.jsonl", {"model": m.name, "event": "trained", "seconds": round(sec, 2), "val_qini": val_qini[m.name]})
        log.info(f"{m.name} trained in {sec:.1f}s val_qini={val_qini[m.name]:.5f} VRAM={vram_info()}")
        if m.name == "dr_learner":
            m.final.get_booster().save_model(str(d / "dr_learner_final.json"))

    t0 = time.time()
    dn = DragonNetCUDA(cfg, FEATURES).fit(tr, va, log)
    files = dn.save(d)
    tau_v = dn.predict_tau(va)
    val_qini["dragonnet"] = qini_coefficient(tau_v, va.treatment.values, va.converted.values)
    registry["models"]["dragonnet"] = {"main_file": "dragonnet_cuda.pt", "files": ["dragonnet_cuda.pt"],
                                       "train_seconds": round(dn.train_seconds, 2), "device": str(dev),
                                       "n_trees_or_params": dn.n_params(), "epochs_run": len(dn.history),
                                       "val_qini": val_qini["dragonnet"]}
    cal = CATECalibrator(assumed_win_rate=cfg["bidding"].get("assumed_win_rate", 1.0)).fit(tau_v, va.treatment.values, va.converted.values)
    joblib.dump(cal, d / "calibrator_dragonnet.joblib")
    registry["calibrators"]["dragonnet"] = "calibrator_dragonnet.joblib"
    log.info(f"dragonnet params={dn.n_params()} val_qini={val_qini['dragonnet']:.5f}")

    best = max(val_qini, key=val_qini.get)
    registry["serving_model"] = best
    # calibrator.joblib = calibrator of the serving model
    joblib.dump(joblib.load(d / registry["calibrators"][best]), d / "calibrator.joblib")
    registry["val_qini"] = val_qini
    (d / "model_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    log.info(f"Serving model = {best}; registry written to {d / 'model_registry.json'}")
    return registry, dn
