#!/usr/bin/env bash
# End-to-end: data -> train -> pytest -> Flask(:5000) + Streamlit(:8501) -> Playwright -> clean shutdown.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
mkdir -p output/{data,models,metrics,plots,screenshots,logs}

echo "=== 1/5 generate synthetic fintech RTB data ==="
$PY src/data/generate_fintech_rtb_data.py
echo "=== 2/5 train ESMM+DCNv2+PLE, censored shader, CUDA XGBoost, calibrators, audits, plots ==="
$PY src/training/train_pipeline.py
echo "=== 3/5 pytest (invariants + <15ms latency SLA) ==="
$PY -m pytest tests -q

echo "=== 4/5 start Flask API :5000 and Streamlit UI :8501 ==="
API_PID=""; UI_PID=""
cleanup() { for p in $API_PID $UI_PID; do kill "$p" 2>/dev/null || true; done; echo "servers stopped"; }
trap cleanup EXIT
$PY src/api/flask_app.py > output/logs/flask_stdout.log 2>&1 & API_PID=$!
$PY -m streamlit run src/ui/streamlit_app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false > output/logs/streamlit_stdout.log 2>&1 & UI_PID=$!

echo "=== 5/5 Playwright verification ==="
$PY scripts/verify_with_playwright.py
echo "Done. Artifacts in output/ (screenshots: output/screenshots)"
