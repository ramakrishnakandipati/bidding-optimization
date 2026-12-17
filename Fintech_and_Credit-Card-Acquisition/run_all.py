"""Cross-platform master entrypoint (same flow as scripts/run_e2e_pipeline.sh).

  1. synthetic data         -> output/data
  2. train ESMM / shader / XGB / calibrators / audits / plots -> output/models, output/metrics, output/plots
  3. pytest (invariants + <15 ms latency SLA)
  4. Flask :5000 + Streamlit :8501 in the background
  5. Playwright verification -> output/screenshots   (servers are always shut down)

Flags: --reuse-data  --skip-train  --skip-tests  --skip-verify
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(cmd: list[str], name: str) -> None:
    print(f"\n=== {name} ===", flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"step failed: {name} (exit {r.returncode})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-data", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    a = ap.parse_args()
    (ROOT / "output" / "logs").mkdir(parents=True, exist_ok=True)
    if not (a.reuse_data or a.skip_train):
        run([PY, "src/data/generate_fintech_rtb_data.py"], "generate data")
    if not a.skip_train:
        run([PY, "src/training/train_pipeline.py"], "train + evaluate")
    if not a.skip_tests:
        run([PY, "-m", "pytest", "tests", "-q"], "pytest")
    if a.skip_verify:
        return 0
    procs: list[subprocess.Popen] = []
    try:
        api = subprocess.Popen([PY, "src/api/flask_app.py"], cwd=ROOT, stdout=open(ROOT / "output/logs/flask_stdout.log", "w"), stderr=subprocess.STDOUT)
        ui = subprocess.Popen([PY, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.port", "8501", "--server.headless", "true",
                               "--browser.gatherUsageStats", "false"], cwd=ROOT, stdout=open(ROOT / "output/logs/streamlit_stdout.log", "w"), stderr=subprocess.STDOUT)
        procs += [api, ui]
        time.sleep(3)
        run([PY, "scripts/verify_with_playwright.py"], "playwright verification")
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
        print("servers stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
