"""PyTorch (CUDA) DragonNet: shared trunk + mu0/mu1 outcome heads + propensity head + targeted regularisation."""
import copy
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.device import get_device
from ..utils.logger import jsonl_append


class DragonNet(nn.Module):
    def __init__(self, d_in, hidden=128, depth=3, dropout=0.1):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout)]
            d = hidden
        self.trunk = nn.Sequential(*layers)

        def head():
            return nn.Sequential(nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1))
        self.h0, self.h1 = head(), head()
        self.prop = nn.Linear(hidden, 1)
        self.eps = nn.Parameter(torch.zeros(1))  # targeted-regularisation epsilon

    def forward(self, x):
        z = self.trunk(x)
        return self.h0(z).squeeze(-1), self.h1(z).squeeze(-1), self.prop(z).squeeze(-1)


def dragon_loss(model, x, t, y, alpha, beta):
    l0, l1, le = model(x)
    logit_y = torch.where(t > 0.5, l1, l0)
    outcome = F.binary_cross_entropy_with_logits(logit_y, y)
    prop = F.binary_cross_entropy_with_logits(le, t)
    e = torch.sigmoid(le).clamp(0.05, 0.95)
    p = torch.sigmoid(logit_y)
    h = t / e - (1 - t) / (1 - e)
    p_tilde = (p.detach() + model.eps * h).clamp(1e-4, 1 - 1e-4)
    targeted = F.binary_cross_entropy(p_tilde, y)
    total = outcome + alpha * prop + beta * targeted
    return total, outcome, prop, targeted


class DragonNetCUDA:
    name = "dragonnet"

    def __init__(self, cfg, features):
        self.cfg, self.features = cfg, features
        self.net = None
        self.mean = self.std = None
        self.history = []
        self.device = get_device()

    def _prep(self, df):
        x = df[self.features].values.astype(np.float32)
        return (x - self.mean) / self.std

    def fit(self, train, val, log=None):
        c = self.cfg["dragonnet"]
        torch.manual_seed(self.cfg["seed"])
        X = train[self.features].values.astype(np.float32)
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        dev = self.device
        tt = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)
        Xt, Tt, Yt = tt(self._prep(train)), tt(train.treatment.values), tt(train.converted.values)
        Xv, Tv, Yv = tt(self._prep(val)), tt(val.treatment.values), tt(val.converted.values)
        self.net = DragonNet(len(self.features), c["hidden"], c["depth"], c["dropout"]).to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c["epochs"])
        n, bs = len(Xt), c["batch_size"]
        best, best_state, bad = float("inf"), None, 0
        t0 = time.time()
        for ep in range(1, c["epochs"] + 1):
            self.net.train()
            perm = torch.randperm(n, device=dev)
            agg = np.zeros(4); nb = 0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                loss = dragon_loss(self.net, Xt[idx], Tt[idx], Yt[idx], c["alpha_prop"], c["beta_targeted"])
                opt.zero_grad(set_to_none=True)
                loss[0].backward()
                opt.step()
                agg += np.array([l.item() for l in loss]); nb += 1
            sched.step()
            tr = agg / nb
            self.net.eval()
            with torch.no_grad():
                vl = [l.item() for l in dragon_loss(self.net, Xv, Tv, Yv, c["alpha_prop"], c["beta_targeted"])]
            rec = {"model": "dragonnet", "epoch": ep, "train_total": tr[0], "train_outcome": tr[1],
                   "train_prop": tr[2], "train_targeted": tr[3], "val_total": vl[0], "val_outcome": vl[1],
                   "val_prop": vl[2], "val_targeted": vl[3], "lr": sched.get_last_lr()[0],
                   "device": str(dev), "elapsed_s": round(time.time() - t0, 2)}
            self.history.append(rec)
            jsonl_append("training_history.jsonl", rec)
            if log and (ep % 5 == 0 or ep == 1):
                log.info(f"DragonNet ep {ep:02d} train={tr[0]:.4f} val={vl[0]:.4f}")
            if vl[0] < best - 1e-5:
                best, best_state, bad = vl[0], copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= c["patience"]:
                    if log: log.info(f"Early stop at epoch {ep}")
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        self.train_seconds = time.time() - t0
        return self

    @torch.no_grad()
    def predict_all(self, df):
        x = torch.tensor(self._prep(df), dtype=torch.float32, device=self.device)
        l0, l1, le = self.net(x)
        p0, p1 = torch.sigmoid(l0), torch.sigmoid(l1)
        return {"mu0": p0.cpu().numpy(), "mu1": p1.cpu().numpy(), "tau": (p1 - p0).cpu().numpy(),
                "e": torch.sigmoid(le).cpu().numpy()}

    def predict_tau(self, df):
        return self.predict_all(df)["tau"]

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())

    def save(self, d):
        p = Path(d) / "dragonnet_cuda.pt"
        torch.save({"state_dict": self.net.state_dict(), "features": self.features, "mean": self.mean,
                    "std": self.std, "dragonnet_cfg": self.cfg["dragonnet"], "history": self.history}, p)
        return [str(p)]

    @classmethod
    def load(cls, path, cfg):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        o = cls(cfg, ck["features"])
        c = ck["dragonnet_cfg"]
        o.mean, o.std, o.history = ck["mean"], ck["std"], ck["history"]
        o.net = DragonNet(len(o.features), c["hidden"], c["depth"], c["dropout"]).to(o.device)
        o.net.load_state_dict(ck["state_dict"])
        o.net.eval()
        return o
