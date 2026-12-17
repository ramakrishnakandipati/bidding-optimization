"""Feature / unit-economics visualisations (saved to output/features and output/plots)."""
from __future__ import annotations

import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ..utils.gpu_utils import out_dir
from ..utils.logger import get_logger

log = get_logger("dpa.viz")
COL = {"revenue_trap": "#c8372d", "profit_gem": "#0f8b6d", "loss_leader": "#d98a1f", "standard": "#a9aeb6"}
plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "font.size": 10})


def _save(fig, name: str, also_plots: bool = True) -> str:
    p = out_dir("features") / name
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    if also_plots:
        shutil.copy(p, out_dir("plots") / name)
    return str(p)


def plot_margin_vs_price(skus: pd.DataFrame) -> str:
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), sharex=True)
    for a, col, title in [(ax[0], "gross_margin_pct", "Gross margin % (price - COGS)"),
                          (ax[1], "net_margin_pct", "Net margin % (after shipping and expected returns)")]:
        for arch in ["standard", "loss_leader", "profit_gem", "revenue_trap"]:
            d = skus[skus.archetype == arch]
            a.scatter(d.retail_price, d[col] * 100, s=10 if arch == "standard" else 16, alpha=0.35 if arch == "standard" else 0.7,
                      color=COL[arch], label=f"{arch.replace('_', ' ')} (n={len(d)})",
                      edgecolor="k" if arch == "revenue_trap" else "none", linewidth=0.3)
        a.set_xscale("log")
        a.axhline(0, color="k", lw=0.8)
        a.axhline(10, color="#999", lw=0.8, ls="--")
        a.set_xlabel("Retail price ($, log)")
        a.set_ylabel("%")
        a.set_title(title)
    traps = skus[skus.archetype == "revenue_trap"]
    ax[1].annotate(f"Revenue Traps: high price, mean net margin {traps.net_margin_pct.mean() * 100:.1f}%",
                   (traps.retail_price.median(), traps.net_margin_pct.median() * 100), xytext=(40, 60), textcoords="offset points",
                   arrowprops=dict(arrowstyle="->", color=COL["revenue_trap"]), color=COL["revenue_trap"], fontsize=9)
    ax[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("SKU unit economics: Revenue Traps vs Profit Gems", fontsize=13)
    return _save(fig, "margin_vs_price_scatter.png")


def plot_category_boxplots(skus: pd.DataFrame) -> str:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    order = ["Electronics", "Apparel", "Luxury Goods", "Accessories", "Home"]
    sns.boxplot(data=skus, x="category", y="base_return_rate", order=order, ax=ax[0], color="#9cc5e8", fliersize=2)
    ax[0].set_title("Return rate by category")
    sns.boxplot(data=skus, x="category", y="net_margin_pct", order=order, ax=ax[1], color="#9fd6c6", fliersize=2)
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_title("Net contribution margin % by category")
    skus = skus.assign(cat_short=skus.category.str.replace(" Goods", ""))
    sns.boxplot(data=skus, x="cat_short", y="expected_basket_margin", order=[c.replace(" Goods", "") for c in order],
                ax=ax[2], color="#f0c987", fliersize=2)
    ax[2].set_yscale("symlog", linthresh=10)
    ax[2].set_title("Expected basket margin ($, incl. halo)")
    for a in ax:
        a.set_xlabel("")
        a.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return _save(fig, "category_return_margin_boxplots.png")


def plot_correlation_heatmap(store: pd.DataFrame, cols: list[str]) -> str:
    keep = [c for c in cols if store[c].nunique() > 2][:30]
    corr = store[keep + ["click", "purchase"]].sample(min(60000, len(store)), random_state=42).corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, square=True, cbar_kws={"shrink": 0.7},
                xticklabels=True, yticklabels=True)
    ax.tick_params(labelsize=7)
    ax.set_title("Feature correlation heatmap (train + holdout sample)")
    return _save(fig, "feature_correlation_heatmap.png")


def plot_feature_importance(imp: pd.DataFrame, top: int = 15) -> str:
    tasks = list(imp.task.unique())
    fig, ax = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 5.4))
    ax = np.atleast_1d(ax)
    for a, t in zip(ax, tasks):
        d = imp[imp.task == t].nlargest(top, "importance").iloc[::-1]
        a.barh(d.feature, d.importance, color="#0f8b6d")
        a.set_title(f"XGBoost (GPU) gain importance: {t}")
        a.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return _save(fig, "xgb_feature_importance.png")


def plot_shap_summary(model, X: pd.DataFrame, name: str = "ctcvr") -> str | None:
    try:
        import shap
        sample = X.sample(min(3000, len(X)), random_state=42)
        sv = shap.TreeExplainer(model).shap_values(sample)
        imp = pd.Series(np.abs(sv).mean(axis=0), index=sample.columns).nlargest(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7, 5.4))
        ax.barh(imp.index, imp.values, color="#2a6fb0")
        ax.set_title(f"Mean |SHAP| ({name} booster)")
        ax.tick_params(axis="y", labelsize=8)
        return _save(fig, "shap_importance.png")
    except Exception as e:  # SHAP is optional; never fail the pipeline on it
        log.warning("SHAP skipped: %s", e)
        return None


def plot_feature_distributions(store: pd.DataFrame) -> str:
    cols = ["net_sku_margin", "net_margin_pct", "expected_basket_margin", "halo_profit", "ln_price", "base_return_rate",
            "recency_days", "cart_abandons_30d"]
    fig, ax = plt.subplots(2, 4, figsize=(15, 6))
    for a, c in zip(ax.ravel(), cols):
        v = store[c]
        if c in ("net_sku_margin", "expected_basket_margin"):
            v = v.clip(v.quantile(0.01), v.quantile(0.99))
        a.hist(v, bins=50, color="#2a6fb0", alpha=0.85)
        a.set_title(c)
    fig.tight_layout()
    return _save(fig, "feature_distributions.png")


def plot_halo_drivers(skus: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for arch in ["standard", "loss_leader", "profit_gem", "revenue_trap"]:
        d = skus[skus.archetype == arch]
        ax.scatter(d.net_sku_margin, d.halo_profit, s=12, alpha=0.6, color=COL[arch], label=arch.replace("_", " "))
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel("Standalone net SKU margin ($, symlog)")
    ax.set_ylabel("Predicted cross-sell halo profit ($)")
    ax.set_title("Loss-leaders: negative standalone margin, high halo profit")
    ax.legend(fontsize=8)
    return _save(fig, "halo_basket_drivers.png")


def make_all_plots(skus: pd.DataFrame, store: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    files = [plot_margin_vs_price(skus), plot_category_boxplots(skus), plot_correlation_heatmap(store, feature_cols),
             plot_feature_distributions(store),
             plot_halo_drivers(skus)]
    log.info("feature plots saved: %d", len(files))
    return files
