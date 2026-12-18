"""Training loops, calibration, checkpointing for both model families."""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

from ..utils.device import gpu_memory, xgb_device
from ..utils.logger import get_logger
from .gbdt_hurdle import XGBHurdle
from .multitask_net import MultiTaskHurdleNet

log = get_logger("vbb.trainer")


def targets(df) -> dict:
    return {"is_cancelled": df["is_cancelled"].to_numpy().astype(np.float32),
            "has_repeat": df["has_repeat_90d"].to_numpy().astype(np.float32),
            "margin": df["realized_repeat_margin_90d"].to_numpy().astype(np.float32)}


class TorchHurdle:
    """Wraps the multi-task net + isotonic calibrators + margin scale for inference."""
    name = "pytorch"

    def __init__(self, cfg: dict, cat_cardinality, n_num, device: torch.device):
        self.cfg, self.device = cfg, device
        self.tweedie_p = cfg["model"]["tweedie_power"]
        self.hp = cfg["model"]["pytorch"]
        self.cat_cardinality, self.n_num = cat_cardinality, n_num
        self.net = self._build().to(device)
        self.iso_cancel = self.iso_repeat = None
        self.margin_scale = 1.0
        self.y_scale = 1.0       # targets are divided by y_scale for numeric stability
        self.history: list[dict] = []

    def _build(self):
        h = self.hp
        return MultiTaskHurdleNet(self.cat_cardinality, self.n_num, h["emb_dim"], h["hidden"], h["n_blocks"],
                                  h["dropout"], self.tweedie_p)

    def _tensors(self, feats, y=None, w=None):
        d = self.device
        t = {"cat": torch.as_tensor(feats["cat"], device=d), "num": torch.as_tensor(feats["num"], device=d)}
        if y is not None:
            t["c"] = torch.as_tensor(y["is_cancelled"], device=d)
            t["r"] = torch.as_tensor(y["has_repeat"], device=d)
            t["m"] = torch.as_tensor(y["margin"] / self.y_scale, device=d)
            t["w"] = torch.as_tensor(w if w is not None else np.ones(len(y["margin"]), np.float32), device=d)
        return t

    def _raw_predict(self, t, bs=16384):
        self.net.eval()
        outs = [[], [], []]
        with torch.no_grad():
            for i in range(0, len(t["cat"]), bs):
                with torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda" and self.hp.get("amp", True)):
                    o = self.net(t["cat"][i:i + bs], t["num"][i:i + bs])
                for k in range(3):
                    outs[k].append(o[k].float())
        lc, lr, mu = [torch.cat(x) for x in outs]
        return torch.sigmoid(lc).cpu().numpy(), torch.sigmoid(lr).cpu().numpy(), (mu * self.y_scale).cpu().numpy()

    def fit(self, ftr, ytr, fva, yva, w_tr=None):
        hp, dev = self.hp, self.device
        rep = ytr["margin"][ytr["has_repeat"] == 1]
        self.y_scale = float(rep.mean()) if len(rep) else 1.0
        tr, va = self._tensors(ftr, ytr, w_tr), self._tensors(fva, yva)
        n = len(tr["c"])
        opt = torch.optim.AdamW(self.net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        steps = hp["epochs"] * ((n + hp["batch_size"] - 1) // hp["batch_size"])
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=steps)
        use_amp = dev.type == "cuda" and self.cfg["gpu"]["amp"]
        self.hp["amp"] = self.cfg["gpu"]["amp"]
        scaler = torch.amp.GradScaler(enabled=use_amp)
        best, best_state, bad = float("inf"), None, 0
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.time()
        for ep in range(hp["epochs"]):
            self.net.train()
            perm = torch.randperm(n, device=dev)
            tot = 0.0
            for i in range(0, n, hp["batch_size"]):
                idx = perm[i:i + hp["batch_size"]]
                with torch.autocast(device_type=dev.type, enabled=use_amp):
                    out = self.net(tr["cat"][idx], tr["num"][idx])
                loss, _ = self.net.loss(out, tr["c"][idx], tr["r"][idx], tr["m"][idx], tr["w"][idx])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.item() * len(idx)
            vl, parts = self._val_loss(va)
            self.history.append({"epoch": ep + 1, "train_loss": tot / n, "val_loss": vl, **parts})
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
            if (ep + 1) % 5 == 0 or ep == 0:
                log.info(f"[torch] ep {ep+1:02d} train={tot/n:.4f} val={vl:.4f} {parts}")
            if bad >= hp["patience"]:
                log.info(f"[torch] early stop at epoch {ep+1}")
                break
        self.train_seconds = time.time() - t0
        self.peak_vram_mib = round(torch.cuda.max_memory_allocated(dev) / 2**20, 1) if dev.type == "cuda" else 0.0
        self.net.load_state_dict(best_state)
        self._calibrate(va, yva)
        return self

    def _val_loss(self, va):
        # evaluate unweighted raw task losses (equal weights) for stable early stopping
        self.net.eval()
        with torch.no_grad():
            out = self.net(va["cat"], va["num"])
            _, parts = self.net.loss(out, va["c"], va["r"], va["m"])
        p = {k: round(float(v), 4) for k, v in parts.items()}
        return float(sum(parts.values())), p

    def _calibrate(self, va, yva):
        pc, pr, mu = self._raw_predict(va)
        nc = yva["is_cancelled"] == 0
        rp = nc & (yva["has_repeat"] == 1)
        self.iso_cancel = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pc, yva["is_cancelled"])
        self.iso_repeat = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pr[nc], yva["has_repeat"][nc])
        self.margin_scale = float(yva["margin"][rp].sum() / max(mu[rp].sum(), 1e-9))

    def predict(self, feats) -> dict:
        pc, pr, mu = self._raw_predict(self._tensors(feats))
        return {"p_cancel": self.iso_cancel.predict(pc), "p_repeat": self.iso_repeat.predict(pr),
                "e_margin": mu * self.margin_scale, "p_cancel_raw": pc, "p_repeat_raw": pr}

    def save(self, path):
        torch.save({"state": self.net.state_dict(), "cat_cardinality": self.cat_cardinality, "n_num": self.n_num,
                    "y_scale": self.y_scale, "margin_scale": self.margin_scale, "hp": self.hp,
                    "tweedie_p": self.tweedie_p}, path)
        joblib.dump({"iso_cancel": self.iso_cancel, "iso_repeat": self.iso_repeat},
                    Path(path).with_name("pytorch_calibrators.joblib"))

    @classmethod
    def load(cls, cfg, path, device):
        ck = torch.load(path, map_location=device, weights_only=False)
        obj = cls(cfg, ck["cat_cardinality"], ck["n_num"], device)
        obj.hp = ck["hp"]; obj.hp.setdefault("amp", cfg["gpu"]["amp"])
        obj.net = obj._build().to(device)
        obj.net.load_state_dict(ck["state"])
        obj.y_scale, obj.margin_scale = ck["y_scale"], ck["margin_scale"]
        cal = joblib.load(Path(path).with_name("pytorch_calibrators.joblib"))
        obj.iso_cancel, obj.iso_repeat = cal["iso_cancel"], cal["iso_repeat"]
        return obj


def train_xgb(cfg, device, Xtr, ytr, Xva, yva, w_tr=None) -> XGBHurdle:
    t0 = time.time()
    m = XGBHurdle(cfg["model"]["xgboost"], xgb_device(device), cfg["model"]["tweedie_power"], cfg["seed"])
    ytr_ = {"is_cancelled": ytr["is_cancelled"], "has_repeat": ytr["has_repeat"], "margin": ytr["margin"]}
    m.fit(Xtr, ytr_, Xva, yva, w_tr)
    m.train_seconds = time.time() - t0
    log.info(f"[xgb] trained on device={m.device} in {m.train_seconds:.1f}s")
    return m
