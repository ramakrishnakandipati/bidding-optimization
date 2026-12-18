"""Diagnostic plots -> output/plots/."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .metrics import decile_lift, reliability_curve, tweedie_dev_np

C = {"pytorch": "#2a6fdb", "xgboost": "#e08a1e", "gross": "#8a8f98", "vbb": "#1f9d6b", "ref": "#999999"}
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "savefig.bbox": "tight"})


def _save(fig, path):
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def reliability(preds: dict, y, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], "--", color=C["ref"], label="perfect")
    for name, p in preds.items():
        r = reliability_curve(y, p)
        ax.plot(r.mean_pred, r.frac_pos, "o-", color=C[name], label=name, ms=4)
    ax.set(xlabel="mean predicted", ylabel="observed frequency", title=title)
    ax.legend(frameon=False)
    return _save(fig, path)


def tweedie_residuals(y, mu_by_model: dict, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, mu in mu_by_model.items():
        r = np.sign(y - mu) * np.sqrt(tweedie_dev_np(y, mu))
        ax.hist(np.clip(r, -6, 6), bins=60, alpha=0.55, color=C[name], label=name, density=True)
    ax.set(title="Tweedie deviance residuals (repeaters)", xlabel="signed sqrt deviance", ylabel="density")
    ax.legend(frameon=False)
    return _save(fig, path)


def decile_plot(v_by_model: dict, v_actual, path):
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for i, (name, v) in enumerate(v_by_model.items()):
        d = decile_lift(v, v_actual)
        ax.plot(d.decile, d.mean_pred, "o-", color=C[name], label=f"{name} predicted")
        if i == 0:
            ax.plot(d.decile, d.mean_actual, "s--", color="#222", label="actual")
    ax.set(xlabel="decile of predicted value", ylabel="mean net margin ($)", title="Decile lift: V̂ vs V_actual", yscale="symlog")
    ax.legend(frameon=False)
    return _save(fig, path)


def gross_vs_vbb(cmp: dict, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, (key, lab) in zip(axes, [("net_margin", "Net margin ($)"), ("net_margin_roas", "Net-margin ROAS"),
                                     ("wasted_share", "Wasted spend share")]):
        vals = [cmp["gross"][key], cmp["vbb"][key]]
        ax.bar(["Gross bidding", "VBB"], vals, color=[C["gross"], C["vbb"]])
        ax.set_title(lab)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:,.2f}" if v < 100 else f"{v:,.0f}", ha="center", va="bottom")
    return _save(fig, path)


def by_channel(cmp: dict, path):
    chs = list(cmp["by_channel"])
    x = np.arange(len(chs))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, [cmp["by_channel"][c]["gross"]["net_margin_roas"] for c in chs], 0.4, color=C["gross"], label="Gross bidding")
    ax.bar(x + 0.2, [cmp["by_channel"][c]["vbb"]["net_margin_roas"] for c in chs], 0.4, color=C["vbb"], label="VBB")
    ax.set_xticks(x, [c.replace(" ", "\n", 1) for c in chs])
    ax.set(ylabel="net-margin ROAS", title="Net-margin ROAS by channel (same budget share)")
    ax.legend(frameon=False)
    return _save(fig, path)


def shaping_hist(v_raw, v_shaped, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    axes[0].hist(np.clip(v_raw, -200, 3000), bins=70, color=C["gross"]); axes[0].set_title("Before shaping (raw V)")
    axes[1].hist(v_shaped, bins=70, color=C["vbb"]); axes[1].set_title("After floor + cap (V_bid)")
    for a in axes:
        a.set_xlabel("value ($)")
    return _save(fig, path)


def model_comparison(rows: dict, path):
    keys = [("auroc_cancel", "AUROC cancel"), ("auroc_repeat", "AUROC repeat"), ("spearman", "Spearman V̂~V")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, (k, lab) in zip(axes, keys):
        names = list(rows)
        ax.bar(names, [rows[n][k] for n in names], color=[C[n] for n in names])
        ax.set_title(lab)
        lo = min(rows[n][k] for n in names)
        ax.set_ylim(max(0, lo - 0.08), min(1, max(rows[n][k] for n in names) + 0.05))
        for i, n in enumerate(names):
            ax.text(i, rows[n][k], f"{rows[n][k]:.3f}", ha="center", va="bottom")
    return _save(fig, path)


def training_curve(history, path):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="train (weighted)")
    ax.plot([h["epoch"] for h in history], [h["val_loss"] for h in history], label="val (sum of tasks)")
    ax.set(xlabel="epoch", title="PyTorch multi-task training"); ax.legend(frameon=False)
    return _save(fig, path)
