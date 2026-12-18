"""Helpers that build model-ready scenario frames (used by plots, UI and API defaults)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..data.synthetic_generator import booking_share, TAU


def scenario_frame(capacity=100, load_factor=0.5, days=30, demand_ratio=1.0, self_price=200.0, margin_frac=0.4,
                   gap=0.0, vertical="hospitality_room", n=None) -> pd.DataFrame:
    """Cartesian-friendly: any argument may be a scalar or array; arrays are broadcast together."""
    a = np.broadcast_arrays(*[np.asarray(x, dtype=object if isinstance(x, str) else float) for x in
                              (capacity, load_factor, days, demand_ratio, self_price, margin_frac, gap)])
    cap, load, t, ratio, price, mf, g = [x.ravel().astype(float) for x in a]
    vert = np.asarray(vertical); tau = TAU[str(vert)] if vert.ndim == 0 else np.where(vert == "hospitality_room", TAU["hospitality_room"], TAU["ecommerce_sku"])
    lam = cap * ratio; gs = booking_share(t, tau)
    rem = np.round(cap * (1 - load))
    low = price * (1 - g)
    d = pd.DataFrame({
        "total_capacity": cap, "remaining_units": rem, "load_factor": 1 - rem / cap, "days_to_expiration": t,
        "pickup_last_7d": lam * np.clip(booking_share(t + 7, tau) - gs, 0, 1),
        "historical_avg_pickup": lam * np.clip(booking_share(t + 7, tau) - gs, 0, 1),
        "organic_demand_forecast": lam * gs, "self_price": price, "lowest_competitor_price": low,
        "second_lowest_price": low * 1.02, "unit_net_margin": price * mf, "vertical": vert if vert.ndim else str(vert)})
    d["vertical"] = np.where(np.ravel(np.broadcast_to(vert, cap.shape)) == "hospitality_room", "hospitality_room", "ecommerce_sku")
    return d


def grid_frame(loads, days, **kw) -> pd.DataFrame:
    L, T = np.meshgrid(loads, days)
    return scenario_frame(load_factor=L.ravel(), days=T.ravel(), **kw)
