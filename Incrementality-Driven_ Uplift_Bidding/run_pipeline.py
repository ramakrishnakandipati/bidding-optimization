"""Single-command orchestrator: data -> feature_viz -> train -> evaluate -> verify."""
import argparse
import subprocess
import sys
import time

from src.utils.config import ROOT, load_config, out_dir
from src.utils.device import get_device, seed_everything
from src.utils.logger import get_logger

STAGES = ["data", "feature_viz", "train", "evaluate", "verify"]


def main():
    ap = argparse.ArgumentParser(description="Uplift bidding pipeline")
    ap.add_argument("--stage", choices=STAGES, help="run a single stage")
    ap.add_argument("--skip", nargs="*", default=[], choices=STAGES, help="stages to skip")
    ap.add_argument("--n-rows", type=int, help="override dataset size")
    a = ap.parse_args()
    cfg = load_config()
    log = get_logger("pipeline")
    seed_everything(cfg["seed"])
    get_device(log)
    stages = [a.stage] if a.stage else [s for s in STAGES if s not in a.skip]
    log.info(f"Stages: {stages}")
    timings = {}
    for st in stages:
        t0 = time.time()
        log.info(f"===== STAGE {st} =====")
        if st == "data":
            from src.data import ghost_ad_generator
            ghost_ad_generator.run(cfg, n_rows=a.n_rows)
        elif st == "feature_viz":
            from src.data import feature_visualizer
            feature_visualizer.run(cfg)
        elif st == "train":
            from src.models.trainer import train_all
            train_all(cfg)
        elif st == "evaluate":
            from src.evaluation import run_eval
            run_eval.run(cfg)
        elif st == "verify":
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "verify_e2e_playwright.py")], cwd=ROOT)
            if r.returncode != 0:
                log.error("verification failed")
                sys.exit(r.returncode)
        timings[st] = round(time.time() - t0, 1)
        log.info(f"Stage {st} done in {timings[st]}s")
    for k in ("data", "models", "viz", "plots", "metrics", "screenshots", "logs"):
        d = out_dir(cfg, k)
        files = sorted(p.name for p in d.iterdir() if p.name != ".gitkeep")
        log.info(f"output/{d.name}: {len(files)} files")
    log.info(f"Pipeline complete: {timings}")


if __name__ == "__main__":
    main()
