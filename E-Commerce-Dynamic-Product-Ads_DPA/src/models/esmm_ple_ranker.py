"""Entire-Space Multi-Task Model with Progressive-Layered-Extraction style experts (CUDA).

Tasks (all trained jointly):
    pCTR      : P(click | impression)                         -- entire impression space
    pCVR      : P(purchase | click)  (implicit; never trained on clicked-only data)
    pCTCVR    : pCTR * pCVR, supervised on ALL impressions     -- removes sample-selection bias (ESMM)
    pReturn   : P(return | purchase)                           -- masked to purchased rows
    margin    : realised basket net margin ($)                 -- masked Huber regression on purchased rows
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from ..utils.gpu_utils import SEED, log_gpu_telemetry, seed_everything
from ..utils.logger import get_logger

log = get_logger("dpa.esmm")
TASKS = ["ctr", "cvr", "ret", "margin"]
MARGIN_SCALE = 100.0


class Expert(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU(), nn.Linear(d_out, d_out), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class ESMMPLE(nn.Module):
    def __init__(self, d_in: int, expert_dim=96, n_shared=2, n_task=2, tower_hidden=64,
                 base_idx: int = 0, base_mean: float = 0.0, base_std: float = 1.0):
        super().__init__()
        self.n_shared, self.n_task = n_shared, n_task
        self.shared = nn.ModuleList([Expert(d_in, expert_dim) for _ in range(n_shared)])
        self.task_experts = nn.ModuleDict({t: nn.ModuleList([Expert(d_in, expert_dim) for _ in range(n_task)]) for t in TASKS})
        self.gates = nn.ModuleDict({t: nn.Linear(d_in, n_shared + n_task) for t in TASKS})
        self.towers = nn.ModuleDict({t: nn.Sequential(nn.Linear(expert_dim, tower_hidden), nn.ReLU(), nn.Linear(tower_hidden, 1))
                                     for t in TASKS})
        self.register_buffer("base_idx", torch.tensor(base_idx))
        self.register_buffer("base_mean", torch.tensor(float(base_mean)))
        self.register_buffer("base_std", torch.tensor(float(base_std)))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        sh = [e(x) for e in self.shared]
        out = {}
        for t in TASKS:
            ex = torch.stack([e(x) for e in self.task_experts[t]] + sh, dim=1)       # B, E, D
            g = torch.softmax(self.gates[t](x), dim=-1).unsqueeze(-1)                # B, E, 1
            out[t] = self.towers[t](torch.sum(ex * g, dim=1)).squeeze(-1)
        base = (x[:, self.base_idx] * self.base_std + self.base_mean) / MARGIN_SCALE  # static expected basket margin prior
        out["margin"] = base + out["margin"]                                          # residual regression head
        return out


def esmm_losses(out, y, w):
    """ESMM objective: BCE(pCTR, click) + BCE(pCTR*pCVR, purchase) on the entire space + masked aux losses."""
    p_ctr = torch.sigmoid(out["ctr"].float())
    p_cvr = torch.sigmoid(out["cvr"].float())
    p_ctcvr = (p_ctr * p_cvr).clamp(1e-7, 1 - 1e-7)
    l_ctr = F.binary_cross_entropy(p_ctr.clamp(1e-7, 1 - 1e-7), y["click"])
    l_ctcvr = F.binary_cross_entropy(p_ctcvr, y["purchase"])
    m = y["purchase"] > 0.5
    if m.any():
        l_ret = F.binary_cross_entropy_with_logits(out["ret"].float()[m], y["returned"][m])
        l_mar = F.huber_loss(out["margin"].float()[m], y["margin"][m], delta=1.0)
    else:
        l_ret = l_mar = torch.zeros((), device=p_ctr.device)
    total = w["ctr"] * l_ctr + w["ctcvr"] * l_ctcvr + w["ret"] * l_ret + w["margin"] * l_mar
    return total, {"ctr": l_ctr.item(), "ctcvr": l_ctcvr.item(), "ret": l_ret.item(), "margin": l_mar.item()}


@torch.no_grad()
def predict_tensor(model: ESMMPLE, x: torch.Tensor) -> dict[str, torch.Tensor]:
    model.eval()
    o = model(x)
    p_ctr, p_cvr = torch.sigmoid(o["ctr"].float()), torch.sigmoid(o["cvr"].float())
    return {"pctr": p_ctr, "pcvr": p_cvr, "pctcvr": p_ctr * p_cvr, "pret": torch.sigmoid(o["ret"].float()),
            "margin": o["margin"].float() * MARGIN_SCALE}


def predict_batched(model, X: np.ndarray, device, bs: int = 65536) -> dict[str, np.ndarray]:
    res: dict[str, list] = {}
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(device)
        for k, v in predict_tensor(model, xb).items():
            res.setdefault(k, []).append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in res.items()}


def _labels(store, idx, device):
    d = store.iloc[idx]
    mar = d.basket_margin.fillna(0.0).values / MARGIN_SCALE
    return {k: torch.tensor(v, dtype=torch.float32, device=device) for k, v in
            {"click": d.click.values, "purchase": d.purchase.values, "returned": d.returned.values, "margin": mar}.items()}


def train_esmm(store, scaler, cfg: dict, device: torch.device, model_path: Path) -> tuple[ESMMPLE, dict]:
    seed_everything(SEED)
    rc = cfg["ranker"]["esmm"]
    cols = scaler.cols
    X = scaler.transform(store[cols])
    tr = np.where(store.split.values == "train")[0]
    va = np.where(store.split.values == "val")[0]
    xt = torch.from_numpy(X[tr]).to(device)
    xv = torch.from_numpy(X[va]).to(device)
    yt, yv = _labels(store, tr, device), _labels(store, va, device)
    b_idx = cols.index("expected_basket_margin")
    model = ESMMPLE(len(cols), rc["expert_dim"], rc["n_shared_experts"], rc["n_task_experts"], rc["tower_hidden"],
                    b_idx, scaler.mean[b_idx], scaler.std[b_idx]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=rc["lr"], weight_decay=rc["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=rc["lr"], total_steps=rc["epochs"] * ((len(tr) + rc["batch_size"] - 1) // rc["batch_size"]))
    amp = bool(cfg["cuda"].get("amp_bf16", True)) and device.type == "cuda"
    w = rc["loss_weights"]
    hist = {"train_total": [], "val_total": [], "train": [], "val": []}
    best, best_state, bad = 1e9, None, 0
    g = torch.Generator(device="cpu").manual_seed(SEED)
    t0 = time.time()
    for ep in range(rc["epochs"]):
        model.train()
        perm = torch.randperm(len(tr), generator=g).to(device)
        run, nb, comp = 0.0, 0, {k: 0.0 for k in ["ctr", "ctcvr", "ret", "margin"]}
        for i in range(0, len(tr), rc["batch_size"]):
            bi = perm[i:i + rc["batch_size"]]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                out = model(xt[bi])
            loss, parts = esmm_losses(out, {k: v[bi] for k, v in yt.items()}, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            run += loss.item()
            nb += 1
            for k in comp:
                comp[k] += parts[k]
        model.eval()
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            vo = model(xv)
        vloss, vparts = esmm_losses(vo, yv, w)
        hist["train_total"].append(run / nb)
        hist["val_total"].append(vloss.item())
        hist["train"].append({k: v / nb for k, v in comp.items()})
        hist["val"].append(vparts)
        log.info("ESMM epoch %d/%d train=%.4f val=%.4f %s", ep + 1, rc["epochs"], run / nb, vloss.item(),
                 {k: round(v, 4) for k, v in vparts.items()})
        if vloss.item() < best - 1e-5:
            best, bad = vloss.item(), 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= rc["patience"]:
                log.info("early stopping at epoch %d", ep + 1)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["train_seconds"] = time.time() - t0
    log_gpu_telemetry("esmm_train_done", seconds=hist["train_seconds"],
                      peak_alloc_mb=(torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0))
    torch.save({"state": model.state_dict(), "d_in": len(cols), "cols": cols,
                "cfg": {**rc, "base_idx": b_idx, "base_mean": float(scaler.mean[b_idx]), "base_std": float(scaler.std[b_idx])}},
               model_path)
    return model, hist


def load_esmm(path: Path, device: torch.device) -> ESMMPLE:
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["cfg"]
    m = ESMMPLE(ck["d_in"], c["expert_dim"], c["n_shared_experts"], c["n_task_experts"], c["tower_hidden"],
                c["base_idx"], c["base_mean"], c["base_std"]).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    return m


def quick_auc(y, p):
    try:
        return float(roc_auc_score(y, p))
    except ValueError:
        return float("nan")
