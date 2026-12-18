"""Synthetic multi-channel hourly auction telemetry.

Ground truth per campaign i (daily):
  R_i(b) = Vmax b^g / (K^g + b^g)     (Hill, g<=1 => concave)
  C_i(b) = c_i (b/b0)^eta              (power law, eta>1 => convex)
Hourly rows distribute the daily totals by diurnal opportunity (auctions x pCVR).
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

HOURS = np.arange(24)


def _diurnal(channel: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """volume, cvr, cpc-competition profiles over 24h for a channel."""
    h = HOURS
    g = lambda mu, s: np.exp(-0.5 * ((h - mu) / s) ** 2)
    if channel == 0:    # search: office-hours volume, steady CVR
        vol = 0.25 + g(11, 3.5) + 0.8 * g(20, 3)
        cvr = 0.6 + 0.6 * g(14, 5) + 0.3 * g(21, 3)
        comp = 0.8 + 0.5 * g(11, 3) + 0.3 * g(20, 2)
    elif channel == 1:  # social: early-morning click spikes w/ low CVR, evening peak
        vol = 0.3 + 0.9 * g(7, 2.0) + 1.3 * g(20.5, 3)
        cvr = 0.35 + 0.25 * g(13, 4) + 0.7 * g(21, 2.5)
        comp = 0.7 + 0.6 * g(20, 3)
    else:               # metasearch: evening booking intent
        vol = 0.3 + 0.6 * g(12, 4) + 1.4 * g(20, 2.8)
        cvr = 0.3 + 0.4 * g(12, 4) + 1.3 * g(21, 2.5)
        comp = 0.75 + 0.7 * g(20, 2.5)
    return vol / vol.mean(), cvr / cvr.mean(), comp / comp.mean()


def make_campaigns(n: int, channel_mix, rng: np.random.Generator) -> pd.DataFrame:
    ch = rng.choice(len(channel_mix), size=n, p=channel_mix)
    b0m = np.array([2.0, 1.0, 1.5])[ch]
    roas_m = np.array([4.0, 2.5, 3.2])[ch]
    b0 = b0m * rng.lognormal(0, 0.3, n)
    g = rng.uniform(0.6, 1.0, n)
    K = b0 * rng.uniform(0.8, 2.0, n)
    eta = rng.uniform(1.1, 1.5, n)
    spend0 = 90.0 * rng.lognormal(0, 0.6, n)
    r0 = spend0 * roas_m * rng.lognormal(0, 0.25, n)
    vmax = r0 * (K ** g + b0 ** g) / b0 ** g
    return pd.DataFrame({
        "campaign_id": np.arange(n), "channel_id": ch, "b0": b0, "gamma": g, "K": K, "vmax": vmax,
        "eta": eta, "spend0": spend0, "auctions_base": 4000 * rng.lognormal(0, 0.5, n),
        "cvr_base": np.array([0.045, 0.02, 0.035])[ch] * rng.lognormal(0, 0.25, n),
        "value_per_conv": np.array([60.0, 45.0, 120.0])[ch] * rng.lognormal(0, 0.2, n),
        "ctr": np.array([0.05, 0.012, 0.03])[ch] * rng.lognormal(0, 0.2, n),
    })


def true_revenue(b, vmax, K, g):
    return vmax * b ** g / (K ** g + b ** g)


def true_cost(b, spend0, b0, eta):
    return spend0 * (b / b0) ** eta


def generate(cfg: dict, n_campaigns: int | None = None, seed: int | None = None):
    """Returns (hourly DataFrame, campaign DataFrame, tensors dict)."""
    d = cfg["data"]
    rng = np.random.default_rng(cfg["seed"] if seed is None else seed)
    N, D = n_campaigns or d["n_campaigns"], d["n_days"]
    camp = make_campaigns(N, d["channel_mix"], rng)
    ch = camp.channel_id.values
    prof = [_diurnal(c) for c in range(3)]
    vol_p = np.stack([prof[c][0] for c in ch])[:, None, :]       # N,1,24
    cvr_p = np.stack([prof[c][1] for c in ch])[:, None, :]
    comp_p = np.stack([prof[c][2] for c in ch])[:, None, :]
    dow = np.arange(D) % 7
    dow_vol = np.array([1.0, 1.02, 1.04, 1.05, 1.1, 0.95, 0.85])[dow][None, :, None]
    dow_val = np.array([1.0, 1.0, 1.02, 1.03, 1.08, 1.1, 0.95])[dow][None, :]
    ln = lambda s, shape: rng.lognormal(0, s, shape)

    A = camp.auctions_base.values[:, None, None] * vol_p * dow_vol * ln(0.10, (N, D, 24))
    q = camp.cvr_base.values[:, None, None] * cvr_p * ln(0.08, (N, D, 24))
    opp = A * q
    share = opp / opp.sum(-1, keepdims=True)
    bid = camp.b0.values[:, None] * ln(0.35, (N, D))                       # daily bid
    p = {k: camp[k].values[:, None] for k in camp.columns}
    rev_d = true_revenue(bid, p["vmax"], p["K"], p["gamma"]) * dow_val * ln(0.05, (N, D))
    cost_d = true_cost(bid, p["spend0"], p["b0"], p["eta"]) * ln(0.05, (N, D))
    spike = np.where(rng.random((N, D, 24)) < 0.03, rng.uniform(1.5, 2.6, (N, D, 24)), 1.0)
    w_sp = A * comp_p * spike
    sp_share = w_sp / w_sp.sum(-1, keepdims=True)
    rev = rev_d[..., None] * share
    spend = cost_d[..., None] * sp_share
    conv = rev / camp.value_per_conv.values[:, None, None]
    clicks = conv / np.maximum(q, 1e-6)
    cpc = spend / np.maximum(clicks, 1e-6)
    imps = clicks / camp.ctr.values[:, None, None]
    pcvr = conv / np.maximum(clicks, 1e-6)

    ii, dd, hh = np.meshgrid(np.arange(N), np.arange(D), HOURS, indexing="ij")
    df = pd.DataFrame({
        "campaign_id": ii.ravel(), "channel_id": ch[ii.ravel()], "day": dd.ravel(), "hour": hh.ravel(),
        "dow": dow[dd.ravel()], "bid": np.repeat(bid.ravel(), 24), "auctions": A.ravel(),
        "impressions": imps.ravel(), "clicks": clicks.ravel(), "cpc": cpc.ravel(), "spend": spend.ravel(),
        "conversions": conv.ravel(), "revenue": rev.ravel(), "pcvr": pcvr.ravel(),
        "cpc_spike": (spike.ravel() > 1).astype(np.int8),
        "win_rate": np.clip(imps.ravel() / A.ravel(), 0, 1)})
    tensors = dict(auctions=A, pcvr=pcvr, bid=bid, rev_d=rev_d, cost_d=cost_d, cpc=cpc, channel=ch,
                   profiles=np.array([[p_[0], p_[1], p_[2]] for p_ in prof]))
    return df, camp, tensors


def save_all(cfg, df, camp, tensors, root: Path, logger=None):
    d = root / cfg["paths"]["data"]
    d.mkdir(parents=True, exist_ok=True)
    vd = cfg["data"]["val_days"]
    maxd = df.day.max()
    train, val = df[df.day <= maxd - vd], df[df.day > maxd - vd]
    train.to_parquet(d / "train.parquet"); val.to_parquet(d / "val.parquet")
    camp.to_parquet(d / "campaigns.parquet")
    np.savez_compressed(d / "tensors.npz", **{k: v for k, v in tensors.items()})
    if logger:
        logger.info("saved data: train=%d val=%d campaigns=%d", len(train), len(val), len(camp))
    return train, val


def eda_plots(df, camp, root: Path, cfg):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pl = root / cfg["paths"]["plots"]; pl.mkdir(parents=True, exist_ok=True)
    names = cfg["data"]["channels"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    for c in range(3):
        s = df[df.channel_id == c].groupby("hour")[["auctions", "conversions", "spend"]].sum()
        ax[0].plot(s.index, s.auctions / s.auctions.mean(), label=names[c])
        ax[1].plot(s.index, (s.conversions / s.conversions.mean()), label=names[c])
        ax[2].plot(s.index, (s.spend / s.conversions) / (s.spend / s.conversions).mean(), label=names[c])
    for a, t in zip(ax, ["Auction volume (norm.)", "Conversions (norm.)", "Cost per conversion (norm.)"]):
        a.set_title(t); a.set_xlabel("hour"); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(pl / "eda_diurnal.png", dpi=120); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    dsum = df.groupby(["day", "channel_id"]).spend.sum().unstack()
    dsum.columns = names[: dsum.shape[1]]; dsum.plot(ax=ax[0], title="Daily spend by channel")
    sp = df.groupby("hour").cpc_spike.mean(); ax[1].bar(sp.index, sp.values); ax[1].set_title("CPC spike rate by hour")
    fig.tight_layout(); fig.savefig(pl / "eda_spend_spikes.png", dpi=120); plt.close(fig)
