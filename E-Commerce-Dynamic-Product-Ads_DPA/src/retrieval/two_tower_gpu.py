"""Stage 1: GPU Two-Tower candidate retrieval with hard business filters (stock + margin floor)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features.feature_engineering import TT_SKU_COLS, TT_USER_COLS
from ..utils.gpu_utils import SEED, log_gpu_telemetry, seed_everything
from ..utils.logger import get_logger

log = get_logger("dpa.retrieval")


def _tower(d_in, hidden, emb):
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, emb))


class TwoTower(nn.Module):
    def __init__(self, d_user, d_sku, hidden=128, emb=64):
        super().__init__()
        self.user = _tower(d_user, hidden, emb)
        self.sku = _tower(d_sku, hidden, emb)

    def user_emb(self, x):
        return F.normalize(self.user(x), dim=-1)

    def sku_emb(self, x):
        return F.normalize(self.sku(x), dim=-1)


class TwoTowerRetriever:
    def __init__(self, cfg: dict, device: torch.device):
        self.cfg, self.device = cfg, device
        self.rc = cfg["retrieval"]
        self.model: TwoTower | None = None
        self.u_mean = self.u_std = self.s_mean = self.s_std = None
        self.sku_emb: torch.Tensor | None = None
        self.valid: torch.Tensor | None = None
        self.sku_ids: np.ndarray | None = None
        self.backend = "torch-cuda" if device.type == "cuda" else "torch-cpu"
        self._faiss = None

    # ------------------------------------------------------------------ data prep
    def _user_x(self, users: pd.DataFrame) -> torch.Tensor:
        a = users[TT_USER_COLS].values.astype(np.float32)
        return torch.from_numpy((a - self.u_mean) / self.u_std).to(self.device)

    def _sku_x(self, skus: pd.DataFrame) -> torch.Tensor:
        a = skus[TT_SKU_COLS].values.astype(np.float32)
        return torch.from_numpy((a - self.s_mean) / self.s_std).to(self.device)

    # ------------------------------------------------------------------ training
    def fit(self, users: pd.DataFrame, skus: pd.DataFrame, events: pd.DataFrame) -> dict:
        seed_everything(SEED)
        ua, sa = users[TT_USER_COLS].values.astype(np.float32), skus[TT_SKU_COLS].values.astype(np.float32)
        self.u_mean, self.u_std = ua.mean(0), ua.std(0) + 1e-6
        self.s_mean, self.s_std = sa.mean(0), sa.std(0) + 1e-6
        self.model = TwoTower(len(TT_USER_COLS), len(TT_SKU_COLS), self.rc["hidden"], self.rc["emb_dim"]).to(self.device)
        tr = events[(events.split == "train") & (events.click == 1)]
        uid = torch.tensor(tr.user_id.values, device=self.device)
        sid = torch.tensor(tr.sku_id.values, device=self.device)
        w = torch.tensor(1.0 + 2.0 * tr.purchase.values, dtype=torch.float32, device=self.device)   # purchases weigh 3x
        ux_all, sx_all = self._user_x(users), self._sku_x(skus)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.rc["lr"], weight_decay=1e-5)
        bs, tau = self.rc["batch_size"], self.rc["temperature"]
        hist = []
        g = torch.Generator(device="cpu").manual_seed(SEED)
        t0 = time.time()
        for ep in range(self.rc["epochs"]):
            self.model.train()
            perm = torch.randperm(len(tr), generator=g).to(self.device)
            tot, nb = 0.0, 0
            for i in range(0, len(tr), bs):
                b = perm[i:i + bs]
                eu = self.model.user_emb(ux_all[uid[b]])
                es = self.model.sku_emb(sx_all[sid[b]])
                logits = eu @ es.T / tau
                same = sid[b].unsqueeze(0) == sid[b].unsqueeze(1)                       # mask duplicate-sku false negatives
                logits = logits.masked_fill(same & ~torch.eye(len(b), dtype=torch.bool, device=self.device), -1e9)
                tgt = torch.arange(len(b), device=self.device)
                loss = (F.cross_entropy(logits, tgt, reduction="none") * w[b]).sum() / w[b].sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                tot += loss.item()
                nb += 1
            hist.append(tot / nb)
            log.info("two-tower epoch %d/%d loss=%.4f", ep + 1, self.rc["epochs"], tot / nb)
        log_gpu_telemetry("two_tower_train_done", seconds=time.time() - t0)
        self.build_index(skus)
        return {"loss": hist, "train_seconds": time.time() - t0}

    # ------------------------------------------------------------------ index
    @torch.no_grad()
    def build_index(self, skus: pd.DataFrame) -> None:
        """Pre-compute SKU embeddings on GPU and the hard business-filter mask."""
        self.model.eval()
        self.sku_emb = self.model.sku_emb(self._sku_x(skus)).contiguous()
        b = self.cfg["business"]
        valid = (skus.stock_qty.values >= b["min_stock"]) & (skus.net_margin_pct.values >= b["min_net_margin_floor"])
        self.valid = torch.tensor(valid, device=self.device)
        self.valid_stock = torch.tensor(skus.stock_qty.values >= b["min_stock"], device=self.device)
        self.sku_ids = skus.sku_id.values
        self._faiss = None
        if self.device.type == "cuda" and self.cfg["cuda"].get("use_faiss_gpu", True):
            try:
                import faiss  # type: ignore
                if hasattr(faiss, "StandardGpuResources"):
                    res = faiss.StandardGpuResources()
                    idx = faiss.GpuIndexFlatIP(res, self.sku_emb.shape[1])
                    idx.add(self.sku_emb.cpu().numpy())
                    self._faiss = (res, idx)
                    self.backend = "faiss-gpu"
            except Exception as e:  # pragma: no cover - depends on faiss build
                log.warning("faiss-gpu unavailable (%s); using torch CUDA matmul", e)
        log.info("SKU index built: %d skus, %d pass business filters, backend=%s",
                 len(skus), int(self.valid.sum()), self.backend)

    @torch.no_grad()
    def retrieve_from_x(self, ux: torch.Tensor, k: int | None = None, apply_filters=True):
        """ux: standardised user features (B, d). Returns (sku_row_idx (B,k), scores (B,k)).
        apply_filters: True/'full' = stock + margin floor, 'stock' = stock only, False/'none' = no filter."""
        mode = {True: "full", False: "none"}.get(apply_filters, apply_filters)
        k = k or self.rc["top_k"]
        self.model.eval()
        eu = self.model.user_emb(ux)
        if self._faiss is not None and mode == "none":
            s, i = self._faiss[1].search(eu.cpu().numpy(), k)
            return torch.from_numpy(i).to(self.device), torch.from_numpy(s).to(self.device)
        scores = eu @ self.sku_emb.T
        if mode in ("full", "stock"):
            mask = self.valid if mode == "full" else self.valid_stock
            scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        s, i = torch.topk(scores, k, dim=1)
        return i, s

    def retrieve(self, users: pd.DataFrame, k: int | None = None, apply_filters=True):
        return self.retrieve_from_x(self._user_x(users), k, apply_filters)

    # ------------------------------------------------------------------ evaluation
    def recall_at_k(self, users: pd.DataFrame, events: pd.DataFrame, k: int = 50) -> dict:
        te = events[(events.split == "test") & (events.click == 1)]
        u_unique = te.user_id.unique()
        urows = users.set_index("user_id").loc[u_unique].reset_index()
        out = {}
        for name, filt in [("unfiltered", False), ("filtered", True)]:
            hits = 0
            total = 0
            retrieved = {}
            for i in range(0, len(urows), 4096):
                chunk = urows.iloc[i:i + 4096]
                idx, _ = self.retrieve(chunk, k, apply_filters=filt)
                for uid, row in zip(chunk.user_id.values, idx.cpu().numpy()):
                    retrieved[uid] = set(row.tolist())
            for u, s in zip(te.user_id.values, te.sku_id.values):
                total += 1
                hits += int(s in retrieved[u])
            out[f"recall@{k}_{name}"] = hits / max(total, 1)
        # random baseline for context
        out["random_recall@k"] = k / len(self.sku_ids)
        return out

    # ------------------------------------------------------------------ persistence
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.model.state_dict(), "u_mean": self.u_mean, "u_std": self.u_std,
                    "s_mean": self.s_mean, "s_std": self.s_std, "d_user": len(TT_USER_COLS), "d_sku": len(TT_SKU_COLS)},
                   directory / "two_tower.pt")
        torch.save({"sku_emb": self.sku_emb.cpu(), "valid": self.valid.cpu(), "sku_ids": torch.tensor(self.sku_ids)},
                   directory / "sku_embeddings.pt")

    @classmethod
    def load(cls, directory: Path, cfg: dict, device: torch.device, skus: pd.DataFrame) -> "TwoTowerRetriever":
        r = cls(cfg, device)
        ck = torch.load(directory / "two_tower.pt", map_location=device, weights_only=False)
        r.u_mean, r.u_std, r.s_mean, r.s_std = ck["u_mean"], ck["u_std"], ck["s_mean"], ck["s_std"]
        r.model = TwoTower(ck["d_user"], ck["d_sku"], r.rc["hidden"], r.rc["emb_dim"]).to(device)
        r.model.load_state_dict(ck["state"])
        r.model.eval()
        r.build_index(skus)
        return r
