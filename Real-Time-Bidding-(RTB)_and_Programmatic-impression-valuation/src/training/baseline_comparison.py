"""Cross-model comparison at every pipeline stage -> output/metrics/model_comparison.json.

Stage 2 (valuation):  logistic regression / constant-rate baselines vs DCNv2+ESMM.
SSB check:            CVR trained on clicked rows only (naive) vs ESMM pCVR vs ground truth.
Stage 3 (price):      context-free log-normal, won-only (censoring ignored) vs censored neural model.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data import features as F  # noqa: E402
from src.inference.rtb_engine import RTBEngine  # noqa: E402
from src.models.bid_shader import censored_nll, norm_cdf  # noqa: E402
from src.training.common import load_frame, load_meta, split_tensors  # noqa: E402
from src.training.evaluate import ece, predict_test  # noqa: E402
from src.utils.gpu_utils import get_device  # noqa: E402
from src.utils.io_utils import out_dir, save_json  # noqa: E402


def design(df, enc=None):
    X_cat = df[F.CAT_FEATURES].astype(str)
    if enc is None:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=True).fit(X_cat)
    from scipy.sparse import csr_matrix, hstack
    cont = df[F.CONT_FEATURES].to_numpy(dtype=float)
    cont = np.column_stack([np.log1p(cont[:, [0, 1, 3, 4]]), cont[:, [2, 5]]])
    mu, sd = (design.mu, design.sd) if hasattr(design, "mu") else (cont.mean(0), cont.std(0) + 1e-6)
    design.mu, design.sd = mu, sd
    return hstack([enc.transform(X_cat), csr_matrix((cont - mu) / sd)]).tocsr(), enc


def m(y, p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return {"auc": float(roc_auc_score(y, p)), "logloss": float(log_loss(y, p)), "ece": ece(y, p)}


def main() -> None:
    df = load_frame()
    tr, te = df[df.split == "train"], df[df.split == "test"].reset_index(drop=True)
    Xtr, enc = design(tr)
    Xte, _ = design(te, enc)
    out: dict = {}
    eng = RTBEngine.get()
    dev, meta = get_device(), load_meta()
    _, data = split_tensors(meta, dev)
    pred = predict_test(eng, data["test"])

    # ---- stage 2: valuation
    lr_ctr = LogisticRegression(C=0.5, max_iter=500).fit(Xtr, tr.click)
    lr_cv = LogisticRegression(C=0.5, max_iter=500).fit(Xtr, tr.converted)
    lr_cvr_click = LogisticRegression(C=0.5, max_iter=500).fit(Xtr[(tr.click == 1).to_numpy()], tr.converted[tr.click == 1])
    base_ctr = float(tr.click.mean())
    base_cv = float(tr.converted.mean())
    p_lr_ctr, p_lr_cv = lr_ctr.predict_proba(Xte)[:, 1], lr_cv.predict_proba(Xte)[:, 1]
    out["valuation"] = {
        "pctr": {"constant_rate": {"auc": 0.5, "logloss": float(log_loss(te.click, np.full(len(te), base_ctr))), "ece": 0.0},
                 "logistic_regression": m(te.click, p_lr_ctr), "dcnv2_esmm": m(te.click, pred["pctr"])},
        "pctcvr": {"constant_rate": {"auc": 0.5, "logloss": float(log_loss(te.converted, np.full(len(te), base_cv))), "ece": 0.0},
                   "logistic_regression": m(te.converted, p_lr_cv), "dcnv2_esmm": m(te.converted, pred["pctcvr"])},
    }
    conv = te.converted.to_numpy() == 1
    lv = np.log(te.booking_value.to_numpy())
    out["valuation"]["value_log_mae"] = {
        "constant_mean": float(np.abs(lv[conv] - np.log(tr.booking_value[tr.converted == 1]).mean()).mean()),
        "dcnv2_esmm": float(np.abs(np.log(pred["value"][conv]) - lv[conv]).mean())}

    # ---- selection-bias check: pCVR vs ground truth over the ENTIRE impression space
    naive_cvr = lr_cvr_click.predict_proba(Xte)[:, 1]
    gt = te.gt_pcvr.to_numpy()
    out["selection_bias"] = {name: {"corr_vs_truth": float(np.corrcoef(p, gt)[0, 1]), "rmse_vs_truth": float(np.sqrt(np.mean((p - gt) ** 2))),
                                    "mean_pred": float(p.mean()), "mean_truth": float(gt.mean())}
                             for name, p in (("naive_cvr_clicked_only_logreg", naive_cvr), ("esmm_pcvr", pred["pcvr"]))}

    # ---- stage 3: clearing-price models (all scored with the same censored NLL on test)
    y = {k: v.cpu() for k, v in data["test"].y.items()}
    n = len(y["won"])
    won = (tr.won == 1)
    lp = np.log(tr.clearing_price[won])
    variants = {
        "won_only_context_free (ignores censoring)": (float(lp.mean()), float(lp.std())),
    }
    # context-free censored MLE
    ty = {k: v.cpu() for k, v in data["train"].y.items()}
    mm, ss = torch.tensor(2.0, requires_grad=True), torch.tensor(-1.0, requires_grad=True)
    opt = torch.optim.Adam([mm, ss], lr=0.05)
    nt = len(ty["won"])
    for _ in range(300):
        opt.zero_grad()
        censored_nll(mm.expand(nt), ss.exp().expand(nt), ty["won"], ty["price"], ty["censor"], ty["signal"]).backward(); opt.step()
    variants["censored_context_free"] = (float(mm), float(ss.exp()))
    res = {}
    for name, (mu0, s0) in variants.items():
        mu_t, sg_t = torch.full((n,), mu0), torch.full((n,), s0)
        pw = norm_cdf((torch.log(y["censor"].clamp_min(1e-6)) - mu_t) / sg_t).numpy()
        res[name] = {"censored_nll": float(censored_nll(mu_t, sg_t, y["won"], y["price"], y["censor"], y["signal"])),
                     "win_prob_ece": ece(y["won"].numpy(), pw), "mean_win_prob": float(pw.mean()), "actual_win_rate": float(y["won"].mean())}
    mu, sg = torch.tensor(pred["mu"]), torch.tensor(pred["sigma"])
    pw = norm_cdf((torch.log(y["censor"].clamp_min(1e-6)) - mu) / sg).numpy()
    res["censored_neural_contextual (ours)"] = {"censored_nll": float(censored_nll(mu, sg, y["won"], y["price"], y["censor"], y["signal"])),
                                                "win_prob_ece": ece(y["won"].numpy(), pw), "mean_win_prob": float(pw.mean()), "actual_win_rate": float(y["won"].mean())}
    out["clearing_price"] = res
    save_json(out, out_dir("metrics") / "model_comparison.json")
    print(pd.json_normalize(out).T.to_string())


if __name__ == "__main__":
    main()
