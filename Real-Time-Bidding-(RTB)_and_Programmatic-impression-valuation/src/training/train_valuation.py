"""Stage 1 training: BCE(pCTR) + BCE(pCTCVR over entire space) + Huber(log booking value | converted)."""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as Fn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.dcnv2_esmm import DCNv2ESMM  # noqa: E402
from src.training.common import cardinalities, load_meta, set_seed, split_tensors  # noqa: E402
from src.utils.gpu_utils import amp_ctx, get_device, gpu_telemetry, make_scaler, maybe_compile  # noqa: E402
from src.utils.io_utils import ensure_output_dirs, load_config, out_dir, save_csv  # noqa: E402
from src.utils.logger import JsonlLogger, get_logger  # noqa: E402


def esmm_loss(out, y, w):
    eps = 1e-7
    l_ctr = Fn.binary_cross_entropy_with_logits(out.ctr_logit, y["click"])
    p = out.pctcvr.clamp(eps, 1 - eps)  # entire-space CTCVR supervision (no click-conditioning => no SSB)
    l_ctcvr = -(y["conv"] * torch.log(p) + (1 - y["conv"]) * torch.log1p(-p)).mean()
    m = y["conv"]
    l_val = (Fn.huber_loss(out.log_value, y["log_value"], reduction="none", delta=1.0) * m).sum() / m.sum().clamp_min(1.0)
    total = w["ctr"] * l_ctr + w["ctcvr"] * l_ctcvr + w["value"] * l_val
    return total, {"ctr": l_ctr.detach(), "ctcvr": l_ctcvr.detach(), "value": l_val.detach()}


@torch.no_grad()
def evaluate_split(model, data, w, bs=8192):
    model.eval()
    parts, ys = [], {k: [] for k in ("click", "conv")}
    agg = {"loss": 0.0, "ctr": 0.0, "ctcvr": 0.0, "value": 0.0}
    n = len(data)
    pc, pt = [], []
    for i in range(0, n, bs):
        idx = torch.arange(i, min(i + bs, n), device=data.cat.device)
        cat, cont, y = data.batch(idx)
        with amp_ctx():
            out = model(cat, cont)
        loss, comps = esmm_loss(out, y, w)
        k = len(idx)
        agg["loss"] += loss.item() * k
        for c in comps:
            agg[c] += comps[c].item() * k
        pc.append(out.pctr.cpu()); pt.append(out.pctcvr.cpu())
        ys["click"].append(y["click"].cpu()); ys["conv"].append(y["conv"].cpu())
    res = {k: v / n for k, v in agg.items()}
    click, conv = torch.cat(ys["click"]).numpy(), torch.cat(ys["conv"]).numpy()
    res["auc_ctr"] = float(roc_auc_score(click, torch.cat(pc).numpy()))
    res["auc_ctcvr"] = float(roc_auc_score(conv, torch.cat(pt).numpy())) if conv.sum() > 0 else float("nan")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-dev", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    v = cfg["valuation"]
    ensure_output_dirs()
    log = get_logger("train_valuation")
    jl = JsonlLogger("train_valuation.jsonl", truncate=True)
    set_seed(cfg["seed"])
    dev = get_device()
    meta = load_meta()
    _, data = split_tensors(meta, dev)
    model = DCNv2ESMM(cardinalities(meta), len(meta["cont_features"]), v["embed_dim_max"], v["cross_layers"],
                      v["cross_rank"], tuple(v["deep_hidden"]), v["dropout"]).to(dev)
    cmodel = maybe_compile(model)
    epochs = v["epochs_fast"] if args.fast_dev else v["epochs_full"]
    bs = 512 if args.fast_dev else v["batch_size"]
    n = len(data["train"])
    steps = epochs * ((n + bs - 1) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=v["lr"], weight_decay=v["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=v["lr"], total_steps=steps, pct_start=0.2)
    scaler = make_scaler()
    best, bad, hist = float("inf"), 0, []
    log.info("device=%s params=%d epochs=%d bs=%d %s", dev, sum(p.numel() for p in model.parameters()), epochs, bs, gpu_telemetry())
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        perm = torch.randperm(n, device=dev)
        tl = 0.0
        for i in range(0, n, bs):
            cat, cont, y = data["train"].batch(perm[i:i + bs])
            with amp_ctx():
                out = cmodel(cat, cont)
            loss, _ = esmm_loss(out, y, v["loss_weights"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(cat)
        va = evaluate_split(model, data["val"], v["loss_weights"])
        row = {"epoch": ep, "train_loss": tl / n, **{f"val_{k}": x for k, x in va.items()}, "sec": time.perf_counter() - t0}
        hist.append(row)
        jl.write(stage="valuation", **row)
        log.info("ep %d train=%.4f val=%.4f aucCTR=%.3f aucCTCVR=%.3f", ep, row["train_loss"], va["loss"], va["auc_ctr"], va["auc_ctcvr"])
        if va["loss"] < best - 1e-5:
            best, bad = va["loss"], 0
            torch.save({"state": model.state_dict(), "cardinalities": cardinalities(meta), "n_cont": len(meta["cont_features"]),
                        "cfg": v, "val_loss": best, "version": "dcnv2_esmm-1.0"}, out_dir("models") / "dcnv2_esmm_best.pt")
        else:
            bad += 1
            if bad >= v["patience"]:
                log.info("early stop"); break
    save_csv(pd.DataFrame(hist), out_dir("metrics") / "training_history.csv")
    log.info("best val loss %.4f", best)


if __name__ == "__main__":
    main()
