"""Vectorised GPU fitting of diminishing-returns curves for N entities at once.

Revenue  R_i(b) = Vmax_i b^g_i / (K_i^g_i + b^g_i)   (Hill; g in (0, gamma_max], gamma_max<=1 => concave)
Cost     C_i(b) = c_i b^eta_i                         (power law; eta>1 => convex)
mROAS_i(b) = R_i'(b) / C_i'(b), strictly decreasing in b, which makes the
Lagrangian best-response monotone and the dual bisection well-posed.
"""
from __future__ import annotations
import torch


class CurveSet:
    """Holds fitted parameters (each shape [N]) and exposes curves + derivatives."""

    def __init__(self, vmax, K, gamma, c, eta):
        self.vmax, self.K, self.gamma, self.c, self.eta = vmax, K, gamma, c, eta

    @property
    def n(self) -> int:
        return self.vmax.numel()

    def to(self, device):
        return CurveSet(*[t.to(device) for t in (self.vmax, self.K, self.gamma, self.c, self.eta)])

    # ---- values -------------------------------------------------------
    def revenue(self, b):
        bg = b.clamp_min(1e-9) ** self.gamma
        return self.vmax * bg / (self.K ** self.gamma + bg)

    def cost(self, b):
        return self.c * b.clamp_min(1e-9) ** self.eta

    # ---- analytic derivatives -----------------------------------------
    def d_revenue(self, b):
        b = b.clamp_min(1e-9)
        Kg = self.K ** self.gamma
        return self.vmax * self.gamma * Kg * b ** (self.gamma - 1) / (Kg + b ** self.gamma) ** 2

    def d_cost(self, b):
        return self.c * self.eta * b.clamp_min(1e-9) ** (self.eta - 1)

    def mroas(self, b):
        return self.d_revenue(b) / self.d_cost(b).clamp_min(1e-12)

    def state(self) -> dict:
        return {k: getattr(self, k).detach().cpu() for k in ("vmax", "K", "gamma", "c", "eta")}

    @staticmethod
    def from_state(s: dict, device="cpu"):
        return CurveSet(*[s[k].to(device) for k in ("vmax", "K", "gamma", "c", "eta")])


def _softplus_inv(x):
    return torch.log(torch.expm1(x.clamp_min(1e-6)))


def fit_curves(bid, rev, cost, device, epochs=600, lr=0.05, lbfgs_iters=30, gamma_max=1.0, logger=None):
    """bid/rev/cost: arrays [N, D] (daily). Fits all N entities simultaneously."""
    b = torch.as_tensor(bid, dtype=torch.float32, device=device)
    R = torch.as_tensor(rev, dtype=torch.float32, device=device)
    C = torch.as_tensor(cost, dtype=torch.float32, device=device)
    Rs, Cs = R.mean(1, keepdim=True), C.mean(1, keepdim=True)
    Rn, Cn = R / Rs, C / Cs                                   # scale-free targets
    bmed = b.median(1).values
    N = b.shape[0]
    # parameters in unconstrained space; Vmax,c are relative to the scales above
    p = {
        "lvmax": torch.log(torch.full((N,), 2.0, device=device)).requires_grad_(),
        "lK": torch.log(bmed).clone().requires_grad_(),
        "gl": torch.zeros(N, device=device).requires_grad_(),            # gamma = gmax*sigmoid
        "lc": torch.zeros(N, device=device).requires_grad_(),
        "le": _softplus_inv(torch.full((N,), 0.3, device=device)).requires_grad_(),  # eta = 1+softplus
    }

    def unpack():
        vmax = p["lvmax"].exp()[:, None]; K = p["lK"].exp()[:, None]
        g = (gamma_max * torch.sigmoid(p["gl"]))[:, None].clamp_min(0.05)
        eta = (1 + torch.nn.functional.softplus(p["le"]))[:, None]
        c_ = p["lc"].exp()[:, None]
        return vmax, K, g, c_, eta

    def loss_fn():
        vmax, K, g, c_, eta = unpack()
        bg = b ** g
        r_hat = vmax * bg / (K ** g + bg)
        c_hat = c_ * (b / bmed[:, None]) ** eta
        per = ((r_hat - Rn) ** 2).mean(1) + ((c_hat - Cn) ** 2).mean(1)
        return per.sum(), per

    opt = torch.optim.Adam(p.values(), lr=lr)
    for ep in range(epochs):
        opt.zero_grad(); l, _ = loss_fn(); l.backward(); opt.step()
    if lbfgs_iters:
        lb = torch.optim.LBFGS(list(p.values()), lr=0.5, max_iter=lbfgs_iters, line_search_fn="strong_wolfe")
        def closure():
            lb.zero_grad(); l, _ = loss_fn(); l.backward(); return l
        try:
            lb.step(closure)
        except Exception as e:  # LBFGS can fail on pathological entities; keep Adam result
            if logger: logger.warning("LBFGS polish skipped: %s", e)
    with torch.no_grad():
        vmax, K, g, c_, eta = unpack()
        _, per = loss_fn()
        # convert back to absolute scale: C = c*Cs*(b/bmed)^eta = [c*Cs/bmed^eta] b^eta
        cs = (c_.squeeze(1) * Cs.squeeze(1)) / bmed ** eta.squeeze(1)
        cs_ = CurveSet((vmax.squeeze(1) * Rs.squeeze(1)), K.squeeze(1), g.squeeze(1), cs, eta.squeeze(1))
    if logger:
        logger.info("fit_curves N=%d final mean loss=%.5f", N, per.mean().item())
    return cs_, per.detach().cpu()


def fit_quality(cs: CurveSet, truth: dict, bids) -> dict:
    """Compare against ground truth on a bid grid (mean abs % error)."""
    dev = cs.vmax.device
    b = torch.as_tensor(bids, dtype=torch.float32, device=dev)
    tr = CurveSet(*[torch.as_tensor(truth[k], dtype=torch.float32, device=dev)[:, None] for k in
                    ("vmax", "K", "gamma", "c", "eta")])
    est = CurveSet(*[getattr(cs, k)[:, None] for k in ("vmax", "K", "gamma", "c", "eta")])
    mape = lambda a, t: ((a - t).abs() / t.abs().clamp_min(1e-6)).mean().item()
    return {"revenue_mape": mape(est.revenue(b), tr.revenue(b)), "cost_mape": mape(est.cost(b), tr.cost(b)),
            "mroas_mape": mape(est.mroas(b), tr.mroas(b))}
