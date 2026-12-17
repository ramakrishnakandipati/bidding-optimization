"""Feature engineering: SKU unit economics, user behavioural vectors, halo basket features.

Key formulas
    net_sku_margin       = price - cogs - shipping - price * pReturn
    expected_basket_margin = net_sku_margin + halo cross-sell profit
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ..utils.gpu_utils import load_config, out_dir
from ..utils.logger import get_logger

log = get_logger("dpa.features")

CATEGORIES = ["Electronics", "Apparel", "Luxury Goods", "Accessories", "Home"]
HALO_REF_PROFIT = 20.0

USER_COLS = [f"u_view_share_{j}" for j in range(5)] + ["u_avg_view_price_log", "u_hist_purchases",
                                                         "u_hist_return_rate", "u_pref_device"]
CONTEXT_COLS = ["floor_cpm", "hour", "dow", "recency_days", "frequency_7d", "cart_abandons_30d"]
SKU_COLS = ["private_label", "ln_price", "retail_price", "shipping_cost", "base_return_rate",
            "halo_basket_multiplier", "gross_margin_pct", "net_margin_pct", "net_sku_margin",
            "expected_basket_margin", "halo_profit", "ln_stock"]
HIST_COLS = ["hist_ctr", "hist_cvr", "hist_ret"]
CROSS_COLS = ["cat_view_share", "price_gap", "abs_price_gap"]
ONEHOT_COLS = [f"cat_{c.replace(' ', '_')}" for c in CATEGORIES] + ["dev_mobile", "dev_desktop", "dev_tablet",
                                                                      "ex_alpha", "ex_beta", "ex_gamma"]
FEATURE_COLS = USER_COLS + CONTEXT_COLS + SKU_COLS + HIST_COLS + CROSS_COLS + ONEHOT_COLS

# Two-tower inputs (user tower: user-level only; sku tower: catalog only)
TT_USER_COLS = [f"u_view_share_{j}" for j in range(5)] + ["u_avg_view_price_log", "u_hist_purchases",
                                                            "u_hist_return_rate", "dev_mobile", "dev_desktop",
                                                            "dev_tablet", "u_mean_freq", "u_mean_abandons"]
TT_SKU_COLS = ["ln_price", "private_label", "net_margin_pct", "base_return_rate", "halo_basket_multiplier",
               "ln_stock", "hist_ctr"] + [c for c in ONEHOT_COLS if c.startswith("cat_")]


# ---------------------------------------------------------------------------------- unit economics
def net_sku_margin(price, cogs, shipping, p_return):
    """Price - COGS - Shipping - Price * pReturn (works on scalars, arrays and tensors)."""
    return price - cogs - shipping - price * p_return


def halo_profit(multiplier, cap: float = 60.0):
    return np.minimum((np.asarray(multiplier) - 1.0) * HALO_REF_PROFIT, cap)


def expected_basket_margin(price, cogs, shipping, p_return, multiplier, cap: float = 60.0):
    """Standalone net SKU margin + predicted cross-sell halo profit."""
    return net_sku_margin(price, cogs, shipping, p_return) + halo_profit(multiplier, cap)


def margin_tier(net_margin_pct: float, tiers: dict) -> str:
    if net_margin_pct >= tiers["platinum"]:
        return "platinum"
    if net_margin_pct >= tiers["gold"]:
        return "gold"
    if net_margin_pct >= tiers["silver"]:
        return "silver"
    if net_margin_pct >= tiers["bronze"]:
        return "bronze"
    return "loss_or_thin"


def enrich_catalog(skus: pd.DataFrame, cap: float = 60.0) -> pd.DataFrame:
    s = skus.copy()
    s["ln_price"] = np.log(s.retail_price)
    s["ln_stock"] = np.log1p(s.stock_qty)
    s["gross_margin_pct"] = (s.retail_price - s.cogs) / s.retail_price
    s["net_sku_margin"] = net_sku_margin(s.retail_price, s.cogs, s.shipping_cost, s.base_return_rate)
    s["net_margin_pct"] = s.net_sku_margin / s.retail_price
    s["halo_profit"] = halo_profit(s.halo_basket_multiplier, cap)
    s["expected_basket_margin"] = s.net_sku_margin + s.halo_profit
    s["is_revenue_trap"] = ((s.net_margin_pct < 0.08) & (s.retail_price >= 300)).astype(int)
    for c in CATEGORIES:
        s[f"cat_{c.replace(' ', '_')}"] = (s.category == c).astype(np.float32)
    s["cat_idx"] = s.category.map({c: i for i, c in enumerate(CATEGORIES)})
    return s


# ---------------------------------------------------------------------------------- target encoding
def _te(sku, y, mask, n, prior, a):
    num = np.bincount(sku, weights=y * mask, minlength=n)
    den = np.bincount(sku, weights=mask, minlength=n)
    return num, den, prior, a


def _enc(num, den, prior, a):
    return (num + a * prior) / (den + a)


def sku_history(ev: pd.DataFrame, n_skus: int) -> pd.DataFrame:
    """Smoothed per-SKU historical CTR / CVR|click / return|purchase from the given events."""
    sku = ev.sku_id.values
    click, buy, ret = ev.click.values.astype(float), ev.purchase.values.astype(float), ev.returned.values.astype(float)
    g_ctr, g_cvr, g_ret = click.mean(), buy.sum() / max(click.sum(), 1), ret.sum() / max(buy.sum(), 1)
    out = pd.DataFrame({"sku_id": np.arange(n_skus)})
    out["hist_ctr"] = _enc(*_te(sku, click, np.ones_like(click), n_skus, g_ctr, 50))
    out["hist_cvr"] = _enc(*_te(sku, buy, click, n_skus, g_cvr, 30))
    out["hist_ret"] = _enc(*_te(sku, ret, buy, n_skus, g_ret, 15))
    return out


# ---------------------------------------------------------------------------------- matrix assembly
def build_matrix(ev: pd.DataFrame, users: pd.DataFrame, skus: pd.DataFrame) -> pd.DataFrame:
    """Assemble the ranker feature frame for (user, sku, context) rows. ``skus`` must be enriched
    and carry hist_* columns. Works for training events and live bid requests alike."""
    # pre-indexed frames (index.name == user_id / sku_id) skip the re-index cost on the hot serving path
    users_i = users if users.index.name == "user_id" else users.set_index("user_id")
    skus_i = skus if skus.index.name == "sku_id" else skus.set_index("sku_id")
    u = users_i.loc[ev.user_id.values, USER_COLS].reset_index(drop=True)
    s = skus_i.loc[ev.sku_id.values]
    f = pd.DataFrame(index=range(len(ev)))
    for c in USER_COLS:
        f[c] = u[c].values
    for c in CONTEXT_COLS:
        f[c] = ev[c].values
    for c in SKU_COLS + HIST_COLS:
        f[c] = s[c].values
    cat_idx = s["cat_idx"].values.astype(int)
    share = u[[f"u_view_share_{j}" for j in range(5)]].values
    f["cat_view_share"] = share[np.arange(len(f)), cat_idx]
    f["price_gap"] = f.ln_price - f.u_avg_view_price_log
    f["abs_price_gap"] = f.price_gap.abs()
    for c in CATEGORIES:
        k = f"cat_{c.replace(' ', '_')}"
        f[k] = s[k].values
    dev = ev["device"].values.astype(int)
    for i, k in enumerate(["dev_mobile", "dev_desktop", "dev_tablet"]):
        f[k] = (dev == i).astype(np.float32)
    ex = ev["exchange"].values.astype(int)
    for i, k in enumerate(["ex_alpha", "ex_beta", "ex_gamma"]):
        f[k] = (ex == i).astype(np.float32)
    return f[FEATURE_COLS].astype(np.float32)


class ServingFeatureBuilder:
    """Pandas-free feature assembly for the hot serving path (identical columns/order to ``build_matrix``)."""

    def __init__(self, skus: pd.DataFrame):
        s = skus.sort_values("sku_id").reset_index(drop=True)
        assert (s.sku_id.values == np.arange(len(s))).all(), "sku_id must equal row position"
        self.cols = FEATURE_COLS
        self.pos = {c: i for i, c in enumerate(FEATURE_COLS)}
        self.sku_arr = {c: s[c].values.astype(np.float32) for c in SKU_COLS + HIST_COLS + [f for f in ONEHOT_COLS if f.startswith("cat_")]}
        self.cat_idx = s["cat_idx"].values.astype(int)

    def build(self, sku_rows: np.ndarray, user: dict, ctx: dict) -> np.ndarray:
        n = len(sku_rows)
        X = np.zeros((n, len(self.cols)), dtype=np.float32)
        P = self.pos
        for c in USER_COLS:
            X[:, P[c]] = user[c]
        for c in CONTEXT_COLS:
            X[:, P[c]] = ctx[c]
        for c, a in self.sku_arr.items():
            X[:, P[c]] = a[sku_rows]
        shares = np.array([user[f"u_view_share_{j}"] for j in range(5)], dtype=np.float32)
        X[:, P["cat_view_share"]] = shares[self.cat_idx[sku_rows]]
        gap = X[:, P["ln_price"]] - np.float32(user["u_avg_view_price_log"])
        X[:, P["price_gap"]] = gap
        X[:, P["abs_price_gap"]] = np.abs(gap)
        X[:, P[["dev_mobile", "dev_desktop", "dev_tablet"][int(ctx["device"])]]] = 1.0
        X[:, P[["ex_alpha", "ex_beta", "ex_gamma"][int(ctx["exchange"])]]] = 1.0
        return X


class Scaler:
    def __init__(self, mean=None, std=None, cols=None):
        self.mean, self.std, self.cols = mean, std, cols

    def fit(self, df: pd.DataFrame) -> "Scaler":
        self.cols = list(df.columns)
        self.mean = df.mean().values.astype(np.float32)
        self.std = df.std().replace(0, 1).fillna(1).values.astype(np.float32)
        return self

    def transform_np(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype(np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return ((df[self.cols].values.astype(np.float32) - self.mean) / self.std).astype(np.float32)

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump({"cols": self.cols, "mean": self.mean.tolist(), "std": self.std.tolist()}, f)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            d = json.load(f)
        return cls(np.array(d["mean"], np.float32), np.array(d["std"], np.float32), d["cols"])


def split_indices(n: int, cfg: dict):
    """Time-ordered split (events are sorted by timestamp)."""
    n_test = int(n * cfg["data"]["holdout_frac"])
    n_val = int(n * cfg["data"]["val_frac"])
    n_train = n - n_test - n_val
    split = np.array(["train"] * n_train + ["val"] * n_val + ["test"] * n_test)
    return split


# ---------------------------------------------------------------------------------- orchestration
def build_feature_store(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    raw = out_dir("features", "raw")
    skus = pd.read_parquet(raw / "skus.parquet")
    users = pd.read_parquet(raw / "users.parquet")
    ev = pd.read_parquet(raw / "events.parquet")
    cap = cfg["business"]["halo_attach_profit_cap"]
    skus = enrich_catalog(skus, cap)
    tiers = cfg["business"]["margin_tiers"]
    skus["margin_tier"] = skus.net_margin_pct.map(lambda v: margin_tier(v, tiers))

    split = split_indices(len(ev), cfg)
    ev["split"] = split
    tr = ev[ev.split == "train"]
    hist = sku_history(tr, len(skus))
    skus = skus.merge(hist, on="sku_id", how="left")

    # user-level aggregates from the training window only (for the two-tower user tower)
    agg = tr.groupby("user_id").agg(u_mean_freq=("frequency_7d", "mean"), u_mean_abandons=("cart_abandons_30d", "mean"))
    users = users.merge(agg, on="user_id", how="left")
    users["u_mean_freq"] = users.u_mean_freq.fillna(tr.frequency_7d.mean())
    users["u_mean_abandons"] = users.u_mean_abandons.fillna(tr.cart_abandons_30d.mean())
    for i, k in enumerate(["dev_mobile", "dev_desktop", "dev_tablet"]):
        users[k] = (users.u_pref_device == i).astype(np.float32)

    X = build_matrix(ev, users, skus)

    # out-of-fold target encoding for training rows (avoids label leakage into the history features)
    n_tr = len(tr)
    folds = np.random.default_rng(42).integers(0, 5, n_tr)
    sku_tr = tr.sku_id.values
    click, buy, ret = (tr.click.values.astype(float), tr.purchase.values.astype(float), tr.returned.values.astype(float))
    g = (click.mean(), buy.sum() / max(click.sum(), 1), ret.sum() / max(buy.sum(), 1))
    n = len(skus)
    full = {"hist_ctr": _te(sku_tr, click, np.ones(n_tr), n, g[0], 50), "hist_cvr": _te(sku_tr, buy, click, n, g[1], 30),
            "hist_ret": _te(sku_tr, ret, buy, n, g[2], 15)}
    for name, (num, den, prior, a) in full.items():
        y, m = {"hist_ctr": (click, np.ones(n_tr)), "hist_cvr": (buy, click), "hist_ret": (ret, buy)}[name]
        vals = np.zeros(n_tr)
        for f in range(5):
            idx = folds == f
            fn = np.bincount(sku_tr[idx], weights=(y * m)[idx], minlength=n)
            fd = np.bincount(sku_tr[idx], weights=m[idx], minlength=n)
            vals[idx] = ((num - fn)[sku_tr[idx]] + a * prior) / ((den - fd)[sku_tr[idx]] + a)
        X.loc[:n_tr - 1, name] = vals.astype(np.float32)

    scaler = Scaler().fit(X.iloc[:n_tr])
    fdir = out_dir("features")
    scaler.to_json(out_dir("models") / "scaler.json")

    labels = ev[["event_id", "user_id", "sku_id", "split", "click", "purchase", "returned", "basket_margin"]].copy()
    store = pd.concat([labels.reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    store.to_parquet(fdir / "feature_store.parquet")
    skus.to_parquet(fdir / "sku_features.parquet")
    users.to_parquet(fdir / "user_features.parquet")
    meta = {"feature_cols": FEATURE_COLS, "n_rows": int(len(store)),
            "splits": pd.Series(split).value_counts().to_dict(), "tt_user_cols": TT_USER_COLS, "tt_sku_cols": TT_SKU_COLS}
    with open(fdir / "feature_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    log.info("feature store built: %s rows, %s features", len(store), len(FEATURE_COLS))
    return {"store": store, "skus": skus, "users": users, "events": ev, "scaler": scaler, "meta": meta}


def load_feature_artifacts() -> dict:
    fdir = out_dir("features")
    return {
        "store": pd.read_parquet(fdir / "feature_store.parquet"),
        "skus": pd.read_parquet(fdir / "sku_features.parquet"),
        "users": pd.read_parquet(fdir / "user_features.parquet"),
        "events": pd.read_parquet(fdir / "raw" / "events.parquet"),
        "scaler": Scaler.from_json(out_dir("models") / "scaler.json"),
    }


if __name__ == "__main__":
    build_feature_store()
