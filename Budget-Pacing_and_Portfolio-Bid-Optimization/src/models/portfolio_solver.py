"""GPU portfolio solvers:  max sum R_i(b_i)  s.t. sum C_i(b_i) <= B,  bmin<=b<=bmax, channel share bounds.

1. dual_bisection_solve : exact Lagrangian dual (budget only). Best response b_i(lam) solves
   mROAS_i(b)=lam (monotone => vectorised bisection); outer bisection on lam until sum C = B.
2. primal_dual_solve    : projected primal-dual ascent with channel min/max share multipliers and an
   optional portfolio ROAS floor. Primal: diagonally preconditioned (Newton-scaled) projected gradient
   ascent on b. Dual: projected subgradient ascent. A final lam-bisection polish guarantees sum C <= B.
Everything is batched over N entities (10k+ in milliseconds on GPU).
"""
from __future__ import annotations
import time
import torch
from .response_curves import CurveSet

DT = torch.float64


def _to64(cs: CurveSet, device) -> CurveSet:
    return CurveSet(*[t.detach().to(device=device, dtype=DT) for t in (cs.vmax, cs.K, cs.gamma, cs.c, cs.eta)])


def best_response(cs: CurveSet, price, bmin, bmax, iters: int = 45):
    """argmax_b R(b) - price*C(b) on [bmin,bmax]; price broadcastable against [N] (e.g. [K,1] -> [K,N]).
    Vectorised bisection on mROAS(b)=price (mROAS is strictly decreasing in b)."""
    dt = cs.vmax.dtype
    price = torch.as_tensor(price, dtype=dt, device=cs.vmax.device)
    shape = torch.broadcast_shapes(price.shape, cs.vmax.shape)
    price = price.expand(shape)
    lo0 = torch.full(shape, float(bmin), dtype=dt, device=price.device) if not torch.is_tensor(bmin) else bmin.expand(shape).clone()
    hi0 = torch.full(shape, float(bmax), dtype=dt, device=price.device) if not torch.is_tensor(bmax) else bmax.expand(shape).clone()
    lo, hi = lo0.clone(), hi0.clone()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        up = cs.mroas(mid) > price           # marginal ROAS still above price -> raise bid
        lo = torch.where(up, mid, lo); hi = torch.where(up, hi, mid)
    b = 0.5 * (lo + hi)
    b = torch.where(cs.mroas(hi0) >= price, hi0, b)      # mROAS above price even at cap
    b = torch.where(cs.mroas(lo0) <= price, lo0, b)      # below price even at floor
    return b


def _grid_search(c, budget, bmin, bmax, lo, hi, K, tol, rounds=60, iters=45):
    """Find smallest lam in [lo,hi] with sum C(b(lam)) <= budget via parallel K-point log-grid refinement."""
    dev, dt = c.vmax.device, c.vmax.dtype
    cost_grid = lambda lams: c.cost(best_response(c, lams[:, None], bmin, bmax, iters)).sum(1)    # [K]
    for _ in range(rounds):
        lams = torch.exp(torch.linspace(float(torch.log(lo)), float(torch.log(hi)), K, dtype=dt, device=dev))
        ok = cost_grid(lams) <= budget                     # cost decreases in lam -> ok is a suffix of True
        j = int(ok.to(torch.int64).argmax())               # first feasible index (0 if none feasible -> hi stays)
        if not bool(ok[j]): break
        hi = lams[j]; lo = lams[j - 1] if j > 0 else lo
        if float((hi - lo) / hi) < tol: break
    return lo, hi


def dual_bisection_solve(cs: CurveSet, budget: float, bmin=0.05, bmax=20.0, tol=1e-10, device=None, k_grid=None):
    """Outer search on the shadow price lam is evaluated on a K-point log grid *in parallel* (GPU: K=64) and refined
    a few rounds. On CUDA the coarse search runs in float32 (consumer GPUs have weak FP64) and is polished in float64,
    so feasibility (sum C <= B) is exact in double precision."""
    dev = device or cs.vmax.device
    c = _to64(cs, dev)
    t0 = time.perf_counter()
    K = k_grid or (64 if dev.type == "cuda" else 8)
    zero = c.cost(best_response(c, 0.0, bmin, bmax)).sum()
    if zero <= budget:                                # budget not binding: everyone at cap
        lam = 0.0; b = best_response(c, 0.0, bmin, bmax)
    else:
        lo = torch.tensor(1e-9, dtype=DT, device=dev)
        hi = c.mroas(torch.full_like(c.vmax, bmin)).max() * 1.01 + 1e-6
        if dev.type == "cuda":
            c32 = CurveSet(*[t.float() for t in (c.vmax, c.K, c.gamma, c.c, c.eta)])
            lo32, hi32 = _grid_search(c32, budget, bmin, bmax, lo.float(), hi.float(), K, 1e-5, iters=26)
            lo, hi = lo32.double() * (1 - 1e-3), hi32.double() * (1 + 1e-3)
            for _ in range(5):                         # make sure the bracket is valid in fp64
                if c.cost(best_response(c, hi, bmin, bmax)).sum() > budget: hi = hi * 1.01
                else: break
            K = 8
        lo, hi = _grid_search(c, budget, bmin, bmax, lo, hi, K, tol)
        lam = float(hi)                                   # feasible side: sum C <= B
        b = best_response(c, lam, bmin, bmax)
    if dev.type == "cuda": torch.cuda.synchronize()
    return _pack(c, b, lam, torch.full_like(c.vmax, lam), budget, bmin, bmax, time.perf_counter() - t0, "dual_bisection")


def _pack(c, b, lam, price_i, budget, bmin, bmax, secs, method, channel=None, extra=None):
    R, C = c.revenue(b), c.cost(b)
    return {"method": method, "b": b, "revenue_i": R, "cost_i": C, "lambda": float(lam), "price_i": price_i,
            "total_revenue": float(R.sum()), "total_cost": float(C.sum()), "budget": float(budget),
            "solve_seconds": secs, "bmin": bmin, "bmax": bmax, "channel": channel, **(extra or {})}


def baseline_scaled_bids(cs: CurveSet, b0, budget, bmin=0.05, bmax=20.0):
    """'Before' policy: scale every entity's current bid by one scalar so total cost meets the budget."""
    c = _to64(cs, cs.vmax.device); b0 = torch.as_tensor(b0, dtype=DT, device=c.vmax.device)
    lo, hi = 1e-3, 1e3
    for _ in range(80):
        s = (lo * hi) ** 0.5
        if c.cost((b0 * s).clamp(bmin, bmax)).sum() > budget: hi = s
        else: lo = s
    b = (b0 * lo).clamp(bmin, bmax)
    return _pack(c, b, float("nan"), torch.zeros_like(b), budget, bmin, bmax, 0.0, "proportional_baseline")


def primal_dual_solve(cs: CurveSet, budget: float, channel, n_channels: int, share_bounds=None,
                      roas_floor: float | None = None, bmin=0.05, bmax=20.0, iters=1500, tol=1e-6,
                      device=None, init=None):
    """share_bounds: [n_channels,2] tensor/list of (min_share,max_share) of total budget."""
    dev = device or cs.vmax.device
    c = _to64(cs, dev)
    ch = torch.as_tensor(channel, device=dev, dtype=torch.long)
    onehot = torch.nn.functional.one_hot(ch, n_channels).to(DT)             # [N,K]
    sb = torch.as_tensor(share_bounds if share_bounds is not None else [[0.0, 1.0]] * n_channels, dtype=DT, device=dev)
    t0 = time.perf_counter()
    start = init if init is not None else dual_bisection_solve(cs, budget, bmin, bmax, device=dev)
    b = start["b"].clone(); lam = max(start["lambda"], 1e-6)
    mu_hi = torch.zeros(n_channels, dtype=DT, device=dev); mu_lo = torch.zeros_like(mu_hi); rho = 0.0
    hist = []
    for k in range(1, iters + 1):
        w = 1.0 + rho
        price_c = lam + rho * (roas_floor or 0.0) + mu_hi - mu_lo
        price_i = (onehot @ price_c).clamp_min(1e-9)
        # primal: Newton-scaled projected gradient step on the Lagrangian (diag. preconditioner by finite diff)
        g = w * c.d_revenue(b) - price_i * c.d_cost(b)
        d = 1e-4 * b.clamp_min(1e-3)
        g2 = w * c.d_revenue(b + d) - price_i * c.d_cost(b + d)
        h = ((g2 - g) / d).clamp(max=-1e-9)                                  # concave => negative curvature
        step = (-g / h).clamp(-0.5 * b, 0.5 * b)
        b = (b + 0.7 * step).clamp(bmin, bmax)
        # dual: projected subgradient ascent with decaying step
        C = c.cost(b); S = onehot.T @ C
        eta = 0.5 / (1 + 0.01 * k) ** 0.75
        v_b = (C.sum() - budget) / budget
        lam = max(1e-9, lam * float(torch.exp(torch.as_tensor(eta * v_b, dtype=DT))))
        mu_hi = (mu_hi + eta * lam * (S - sb[:, 1] * budget) / budget).clamp_min(0)
        mu_lo = (mu_lo + eta * lam * (sb[:, 0] * budget - S) / budget).clamp_min(0)
        if roas_floor is not None:
            rho = max(0.0, rho + eta * 0.2 * (roas_floor * float(C.sum()) - float(c.revenue(b).sum())) / max(budget, 1))
        viol = max(float(v_b), float(((S - sb[:, 1] * budget) / budget).max()), float(((sb[:, 0] * budget - S) / budget).max()))
        if k % 50 == 0: hist.append((k, viol, float(c.revenue(b).sum())))
        if k > 50 and abs(float(v_b)) < tol and viol < tol * 10 and float(g.abs().max() / price_i.mean()) < 1e-3 and k % 5 == 0:
            break
    # polish: with channel prices fixed, re-solve lam by bisection so that sum C <= B exactly
    nu = (mu_hi - mu_lo) + rho * (roas_floor or 0.0)
    w = 1.0 + rho
    def BR(l):
        pi = onehot @ (l + nu)
        cw = CurveSet(c.vmax * w, c.K, c.gamma, c.c, c.eta)                  # w * R scales vmax
        return best_response(cw, pi.clamp_min(1e-9), bmin, bmax)
    lo, hi = 1e-9, max(lam * 50, 1.0)
    if c.cost(BR(lo)).sum() <= budget: hi = lo
    else:
        for _ in range(80):
            m = (lo * hi) ** 0.5
            if c.cost(BR(m)).sum() > budget: lo = m
            else: hi = m
    lam = hi; b = BR(lam)
    price_i = onehot @ (lam + nu)
    if dev.type == "cuda": torch.cuda.synchronize()
    return _pack(c, b, lam, price_i, budget, bmin, bmax, time.perf_counter() - t0, "primal_dual_pgd", ch,
                 {"mu_hi": mu_hi.cpu().tolist(), "mu_lo": mu_lo.cpu().tolist(), "rho": rho, "iters": k,
                  "history": hist, "w": w})


def channel_summary(res, channel, n_channels, names=None):
    ch = torch.as_tensor(channel, device=res["b"].device, dtype=torch.long)
    out = []
    for k in range(n_channels):
        m = ch == k
        mro = res.get("mroas_i")
        cost, rev = float(res["cost_i"][m].sum()), float(res["revenue_i"][m].sum())
        out.append({"channel": names[k] if names else k, "n": int(m.sum()), "budget": cost, "share": cost / max(res["total_cost"], 1e-9),
                    "revenue": rev, "roas": rev / max(cost, 1e-9)})
    return out


def kkt_report(cs: CurveSet, res: dict, channel, n_channels, share_bounds=None, tol_bound=1e-6) -> dict:
    """Stationarity / complementary slackness / feasibility / mROAS equalisation."""
    c = _to64(cs, res["b"].device)
    b, bmin, bmax = res["b"], res["bmin"], res["bmax"]
    ch = torch.as_tensor(channel, device=b.device, dtype=torch.long)
    price = res["price_i"]
    w = res.get("w", 1.0)
    mr = w * c.mroas(b)                                  # effective mROAS (w=1 unless ROAS floor active)
    interior = (b > bmin * (1 + 1e-4)) & (b < bmax * (1 - 1e-4))
    stat = ((mr - price).abs() / price.clamp_min(1e-9))[interior]
    at_hi = b >= bmax * (1 - 1e-4); at_lo = b <= bmin * (1 + 1e-4)
    sign_ok = bool(((mr[at_hi] >= price[at_hi] * (1 - 1e-3)).all() if at_hi.any() else True) and
                   ((mr[at_lo] <= price[at_lo] * (1 + 1e-3)).all() if at_lo.any() else True))
    B = res["budget"]
    S = torch.zeros(n_channels, dtype=DT, device=b.device).index_add_(0, ch, res["cost_i"])
    sb = torch.as_tensor(share_bounds if share_bounds is not None else [[0, 1]] * n_channels, dtype=DT, device=b.device)
    share = S / B
    viol_share = torch.maximum(share - sb[:, 1], sb[:, 0] - share).clamp_min(0).max().item()
    ch_mroas = []
    for k in range(n_channels):
        m = interior & (ch == k)
        ch_mroas.append(float(mr[m].mean()) if m.any() else float("nan"))
    spread_within = float((mr[interior].std() / mr[interior].mean())) if interior.sum() > 1 else 0.0
    # equalisation is judged per price level: relative deviation of mROAS from its own channel price
    return {
        "primal_budget_violation": max(0.0, (res["total_cost"] - B) / B),
        "channel_share_violation": viol_share,
        "stationarity_max_rel": float(stat.max()) if stat.numel() else 0.0,
        "stationarity_mean_rel": float(stat.mean()) if stat.numel() else 0.0,
        "bound_sign_conditions_ok": sign_ok,
        "complementary_slackness_budget": abs(res["lambda"] * (res["total_cost"] - B)) / max(B, 1.0),
        "lambda": res["lambda"],
        "interior_fraction": float(interior.double().mean()),
        "channel_mean_mroas": ch_mroas,
        "channel_shares": share.cpu().tolist(),
        "mroas_cv_interior": spread_within,
        "mroas_channel_gap_rel": (max(x for x in ch_mroas if x == x) - min(x for x in ch_mroas if x == x)) /
                                  max(1e-9, max(x for x in ch_mroas if x == x)) if any(x == x for x in ch_mroas) else 0.0,
    }
