"""Stage 2 training: censored negative log-likelihood of log-normal clearing prices."""
from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.bid_shader import ClearingPriceNet, censored_nll  # noqa: E402
from src.training.common import cardinalities, load_meta, set_seed, split_tensors  # noqa: E402
from src.utils.gpu_utils import amp_ctx, get_device, make_scaler  # noqa: E402
from src.utils.io_utils import ensure_output_dirs, load_config, out_dir, save_csv  # noqa: E402
from src.utils.logger import JsonlLogger, get_logger  # noqa: E402


def nll_on(model, data, bs=8192) -> float:
    model.eval()
    tot, n = 0.0, len(data)
    with torch.no_grad():
        for i in range(0, n, bs):
            idx = torch.arange(i, min(i + bs, n), device=data.cat.device)
            cat, cont, y = data.batch(idx)
            with amp_ctx():
                mu, sg = model(cat, cont)
            tot += censored_nll(mu, sg, y["won"], y["price"], y["censor"], y["signal"]).item() * len(idx)
    return tot / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-dev", action="store_true")
    args = ap.parse_args()
    cfg = load_config(); s = cfg["shading"]
    ensure_output_dirs()
    log = get_logger("train_shading"); jl = JsonlLogger("train_shading.jsonl", truncate=True)
    set_seed(cfg["seed"])
    dev = get_device(); meta = load_meta()
    _, data = split_tensors(meta, dev)
    model = ClearingPriceNet(cardinalities(meta), len(meta["cont_features"]), tuple(s["hidden"])).to(dev)
    epochs = s["epochs_fast"] if args.fast_dev else s["epochs_full"]
    bs = 512 if args.fast_dev else s["batch_size"]
    n = len(data["train"])
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=s["lr"], total_steps=epochs * ((n + bs - 1) // bs), pct_start=0.2)
    scaler = make_scaler()
    best, bad, hist = float("inf"), 0, []
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.perf_counter()
        perm = torch.randperm(n, device=dev); tl = 0.0
        for i in range(0, n, bs):
            cat, cont, y = data["train"].batch(perm[i:i + bs])
            with amp_ctx():
                mu, sg = model(cat, cont)
            loss = censored_nll(mu, sg, y["won"], y["price"], y["censor"], y["signal"])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tl += loss.item() * len(cat)
        va = nll_on(model, data["val"])
        row = {"epoch": ep, "train_nll": tl / n, "val_nll": va, "sec": time.perf_counter() - t0}
        hist.append(row); jl.write(stage="shading", **row)
        log.info("ep %d train_nll=%.4f val_nll=%.4f", ep, row["train_nll"], va)
        if va < best - 1e-5:
            best, bad = va, 0
            torch.save({"state": model.state_dict(), "cardinalities": cardinalities(meta), "n_cont": len(meta["cont_features"]),
                        "hidden": s["hidden"], "val_nll": best, "version": "bid_shader-1.0"}, out_dir("models") / "bid_shader_best.pt")
        else:
            bad += 1
            if bad >= s["patience"]:
                break
    save_csv(pd.DataFrame(hist), out_dir("metrics") / "shading_history.csv")


if __name__ == "__main__":
    main()
