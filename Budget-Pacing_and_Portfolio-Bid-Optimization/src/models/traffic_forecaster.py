"""Next-24h auction volume & pCVR forecasting: GPU LSTM-attention + GPU XGBoost baseline.

Series = (campaign) hourly [auctions, pcvr]. Targets: next 24h of both. Metrics: WAPE/MAPE on held-out days.
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn


def build_windows(A, Q, lookback, horizon, stride=1, t0=0):
    """A,Q: [N, D*24] hourly. Returns X [M,lookback,F], Y [M,horizon,2], meta (series idx, start)."""
    N, T = A.shape
    la, lq = np.log1p(A), np.log(np.maximum(Q, 1e-6))
    tt = np.arange(T) + t0
    hrs = tt % 24
    feats_t = np.stack([np.sin(2 * np.pi * hrs / 24), np.cos(2 * np.pi * hrs / 24),
                        np.sin(2 * np.pi * (tt // 24 % 7) / 7), np.cos(2 * np.pi * (tt // 24 % 7) / 7)], -1)
    X, Y, meta = [], [], []
    for s in range(0, T - lookback - horizon + 1, stride):
        sl = slice(s, s + lookback); tl = slice(s + lookback, s + lookback + horizon)
        mu_a, mu_q = la[:, sl].mean(1, keepdims=True), lq[:, sl].mean(1, keepdims=True)  # per-window normalisation
        x = np.concatenate([(la[:, sl] - mu_a)[..., None], (lq[:, sl] - mu_q)[..., None],
                            np.broadcast_to(feats_t[sl], (N, lookback, 4))], -1)
        y = np.stack([la[:, tl] - mu_a, lq[:, tl] - mu_q], -1)
        X.append(x); Y.append(y); meta.append(np.stack([np.arange(N), np.full(N, s), mu_a[:, 0], mu_q[:, 0]], -1))
    return (np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32), np.concatenate(meta))


class LSTMAttentionForecaster(nn.Module):
    def __init__(self, in_feat=6, hidden=64, heads=4, horizon=24, out=2):
        super().__init__()
        self.lstm = nn.LSTM(in_feat, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.attn = nn.MultiheadAttention(hidden, heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Sequential(nn.Linear(2 * hidden, 128), nn.GELU(), nn.Linear(128, horizon * out))
        self.horizon, self.out = horizon, out

    def forward(self, x):
        h, _ = self.lstm(x)
        a, _ = self.attn(h[:, -1:], h, h)                       # last state attends over the lookback
        z = torch.cat([self.norm(a[:, 0] + h[:, -1]), h[:, -1]], -1)
        return self.head(z).view(-1, self.horizon, self.out)


def train_lstm(A, Q, cfg, device, logger=None, train_days=48):
    f = cfg["forecaster"]
    rng = np.random.default_rng(cfg["seed"])
    sel = rng.choice(A.shape[0], size=min(f["n_series"] * 3, A.shape[0]), replace=False)
    cut = train_days * 24
    X, Y, _ = build_windows(A[sel][:, :cut], Q[sel][:, :cut], f["lookback"], f["horizon"], stride=3)
    n = len(X); idx = rng.permutation(n); nv = n // 10
    Xt, Yt = torch.tensor(X, device=device), torch.tensor(Y, device=device)
    tr, va = torch.tensor(idx[nv:], device=device), torch.tensor(idx[:nv], device=device)
    model = LSTMAttentionForecaster(6, f["hidden"], f["heads"], f["horizon"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=f["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=f["lr"], total_steps=f["epochs"] * (len(tr) // f["batch_size"] + 1))
    curve = []
    for ep in range(f["epochs"]):
        model.train(); perm = tr[torch.randperm(len(tr), device=device)]; tot = 0.0
        for i in range(0, len(perm), f["batch_size"]):
            b = perm[i:i + f["batch_size"]]
            loss = nn.functional.smooth_l1_loss(model(Xt[b]), Yt[b], beta=0.1)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad(): vl = nn.functional.smooth_l1_loss(model(Xt[va]), Yt[va], beta=0.1).item()
        curve.append((ep, tot / len(tr), vl))
        if logger and ep % 5 == 0: logger.info("LSTM ep%d train=%.4f val=%.4f", ep, tot / len(tr), vl)
    return model, curve


@torch.no_grad()
def lstm_forecast(model, A_hist, Q_hist, cfg, device, end_day=0):
    """A_hist,Q_hist [N, >=lookback] -> (vol_hat [N,24], pcvr_hat [N,24]) for the 24h after the last hour."""
    f = cfg["forecaster"]; L = f["lookback"]
    A_hist, Q_hist = A_hist[:, -L:], Q_hist[:, -L:]
    T0 = A_hist.shape[1]
    # time features assume history ends on a day boundary (hour 0 follows); dow phase carried via arg-less approx
    X, _, meta = build_windows(np.concatenate([A_hist, np.ones((A_hist.shape[0], f["horizon"]))], 1),
                               np.concatenate([Q_hist, np.full((A_hist.shape[0], f["horizon"]), 0.03)], 1), L, f["horizon"], t0=end_day * 24 - L)
    model.eval()
    y = model(torch.tensor(X, device=device)).cpu().numpy()
    vol = np.expm1(y[..., 0] + meta[:, 2:3]); pc = np.exp(y[..., 1] + meta[:, 3:4])
    return vol, pc


# ---------------- XGBoost baseline ----------------
def _tab_features(A, Q, bidday=None):
    N, T = A.shape
    rows = []
    hrs = np.tile(np.arange(24), T // 24)
    for lag in (24, 48, 168):
        rows.append(np.roll(A, lag, 1)); rows.append(np.roll(Q, lag, 1))
    base = np.stack(rows, -1)                                              # N,T,6
    f = np.concatenate([base, np.broadcast_to(hrs[None, :, None], (N, T, 1)),
                        np.broadcast_to((np.arange(T) // 24 % 7)[None, :, None], (N, T, 1)),
                        np.broadcast_to(np.arange(N)[:, None, None], (N, T, 1))], -1)
    return f[:, 168:].reshape(-1, f.shape[-1]), (A[:, 168:].ravel(), Q[:, 168:].ravel())


def train_xgb(A, Q, cfg, train_days=48, logger=None):
    import xgboost as xgb
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    p = cfg["forecaster"]["xgb"]
    X, (ya, yq) = _tab_features(A[:, :train_days * 24], Q[:, :train_days * 24])
    mk = lambda: xgb.XGBRegressor(tree_method="hist", device=dev, n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                  learning_rate=p["learning_rate"], subsample=0.8, colsample_bytree=0.9)
    ma, mq = mk().fit(X, np.log1p(ya)), mk().fit(X, np.log(np.maximum(yq, 1e-6)))
    if logger: logger.info("XGB trained device=%s rows=%d", dev, len(X))
    return {"vol": ma, "pcvr": mq, "device": dev}


def xgb_forecast_days(models, A, Q, first_day, n_days):
    """Predict hourly volume/pcvr for days [first_day, first_day+n_days) using 24h/48h/168h lags (actual history)."""
    T = (first_day + n_days) * 24
    X, _ = _tab_features(A[:, :T], Q[:, :T])
    N = A.shape[0]; per = (T - 168)
    X = X.reshape(N, per, -1)[:, first_day * 24 - 168:]
    X = X.reshape(-1, X.shape[-1])
    pa = np.expm1(models["vol"].predict(X)).reshape(N, -1); pq = np.exp(models["pcvr"].predict(X)).reshape(N, -1)
    return pa, pq


def wape(pred, true): return float(np.abs(pred - true).sum() / np.abs(true).sum())
def mape(pred, true): return float((np.abs(pred - true) / np.maximum(np.abs(true), 1e-9)).mean())


def ideal_spend_trajectory(vol_hat, pcvr_hat, budget):
    """Opportunity-weighted ideal cumulative spend S*_{i,t}. Inputs [N,24] (or [24]); budget scalar or [N]."""
    v = np.atleast_2d(vol_hat); q = np.atleast_2d(pcvr_hat)
    w = v * q; w = w / w.sum(1, keepdims=True)
    B = np.broadcast_to(np.asarray(budget, dtype=float).reshape(-1, 1), (v.shape[0], 1))
    return np.cumsum(w, 1) * B
