#!/usr/bin/env bash
# One-command pipeline: data -> feature viz -> GPU training -> eval+plots -> tests -> API+UI -> screenshots -> verify.
# Usage: ./run_e2e.sh [--fast-dev|--full]
set -euo pipefail
cd "$(dirname "$0")"
MODE="--full"; [[ "${1:-}" == "--fast-dev" ]] && MODE="--fast-dev"
PY="${PYTHON:-python}"
API_PORT=5000; UI_PORT=8501
export PYTHONPATH="$PWD" PYTHONIOENCODING=utf-8
step() { echo; echo "=== $* ==="; }

mkdir -p data output/{models,feature_visualizations,plots,screenshots,metrics,logs}
PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    [[ -n "$pid" ]] || continue
    kill "$pid" 2>/dev/null || taskkill //PID "$pid" //T //F >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT

step "1/8 synthetic OpenRTB data ($MODE)";  $PY src/data/synthetic_rtb_generator.py $([[ $MODE == --fast-dev ]] && echo --fast-dev)
step "2/8 feature visualizations";          $PY src/data/feature_visualizer.py
step "3/8 train valuation (DCNv2+ESMM)";    $PY src/training/train_valuation.py $([[ $MODE == --fast-dev ]] && echo --fast-dev)
step "4/8 train bid shader (censored NLL)"; $PY src/training/train_shading.py $([[ $MODE == --fast-dev ]] && echo --fast-dev)
step "5/8 evaluation + plots";              $PY src/training/evaluate.py; $PY src/training/plot_generator.py
step "6/8 pytest";                          $PY -m pytest -q tests

step "7/8 start Flask (:$API_PORT) + Streamlit (:$UI_PORT)"
$PY api/app.py > output/logs/flask_stdout.log 2>&1 & PIDS+=($!)
$PY -m streamlit run ui/streamlit_app.py --server.headless true --server.port $UI_PORT --browser.gatherUsageStats false > output/logs/streamlit_stdout.log 2>&1 & PIDS+=($!)
wait_for() { for _ in $(seq 1 90); do curl -sf "$1" >/dev/null 2>&1 && return 0; sleep 1; done; echo "timeout waiting for $1"; return 1; }
wait_for "http://127.0.0.1:$API_PORT/health"
wait_for "http://127.0.0.1:$UI_PORT/_stcore/health"
step "8/8 screenshots"; $PY tests/capture_screenshots.py --api "http://127.0.0.1:$API_PORT" --ui "http://127.0.0.1:$UI_PORT"

step "verify outputs"
MISSING=0
FILES=(
  output/models/dcnv2_esmm_best.pt output/models/bid_shader_best.pt output/models/feature_metadata.json
  output/feature_visualizations/01_ctr_cvr_by_intent_and_creative.png output/feature_visualizations/02_censored_vs_observed_clearing_prices.png
  output/feature_visualizations/03_feature_cross_lift_heatmap.png output/feature_visualizations/04_booking_value_distributions.png
  output/feature_visualizations/05_sparse_feature_cardinality_and_drift.png
  output/plots/01_training_validation_curves.png output/plots/02_pctr_pcvr_calibration_and_roc.png output/plots/03_dcnv2_cross_layer_importance.png
  output/plots/04_bid_shading_surplus_curves.png output/plots/05_auction_strategy_comparison.png output/plots/06_gpu_inference_latency_profile.png
  output/screenshots/01_flask_swagger_api.png output/screenshots/02_streamlit_tab1_live_bid_inspector.png output/screenshots/03_streamlit_tab2_auction_strategy_arena.png
  output/screenshots/04_streamlit_tab3_batch_latency_profiler.png output/screenshots/05_streamlit_tab4_diagnostics_and_visuals.png output/screenshots/06_streamlit_tab5_architecture_playground.png output/screenshots/07_streamlit_tab6_end_to_end_flow.png
  output/metrics/training_history.csv output/metrics/valuation_metrics.json output/metrics/shading_metrics.json
  output/metrics/auction_counterfactual_comparison.json output/metrics/gpu_latency_benchmarks.json
  output/logs/pipeline.log output/logs/train_valuation.jsonl output/logs/train_shading.jsonl output/logs/evaluation_audit.log output/logs/api_telemetry.jsonl
)
for f in "${FILES[@]}"; do
  if [[ -s "$f" ]]; then echo "  ok   $f"; else echo "  MISSING/EMPTY $f"; MISSING=$((MISSING+1)); fi
done
if [[ $MISSING -ne 0 ]]; then echo "FAILED: $MISSING expected files missing"; exit 1; fi
echo; echo "E2E PIPELINE PASSED (${#FILES[@]} artifacts verified)"
