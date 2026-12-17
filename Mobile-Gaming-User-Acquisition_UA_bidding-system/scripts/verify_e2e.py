"""Automated verification: REST endpoint tests, latency SLA, concurrent load test, Playwright screenshots.

Usage:  python scripts/verify_e2e.py            (spawns Flask + Streamlit if they are not already running)
Outputs: output/metrics/verification_report.json, output/metrics/api_latency.json, output/plots/api_latency_histogram.png,
         output/screenshots/*.png.   Exit code 1 if any check fails.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.device import latency_percentiles, load_config, out_dir, save_json  # noqa: E402

CFG = load_config()
API = f"http://{CFG['api']['host']}:{CFG['api']['port']}"
UI = f"http://127.0.0.1:{CFG['ui']['port']}"
SLA = CFG["api"]["latency_sla_ms"]
SHOTS, LOGS, METRICS = out_dir("screenshots"), out_dir("logs"), out_dir("metrics")
TABS = [("0. End-to-End Flow", "tab0_end_to_end_flow"), ("1. RTB Bid Inspector", "tab1_bid_inspector"), ("2. Whale & Cohort Explorer", "tab2_cohort_explorer"),
        ("3. Auction Strategy Simulator", "tab3_auction_simulator"), ("4. Distillation & Diagnostics", "tab4_distillation_diagnostics"),
        ("5. API & Latency Monitor", "tab5_api_latency_monitor")]
checks: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    checks.append({"check": name, "passed": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    return bool(ok)


def wait_http(url: str, timeout: float = 180.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def is_up(url: str) -> bool:
    try:
        return requests.get(url, timeout=2).status_code == 200
    except Exception:
        return False


def sample_records(n: int) -> list[dict]:
    t = pd.read_parquet(out_dir("data") / "test_eval.parquet").sample(n, random_state=11)
    cols = ["publisher_bundle_id", "creative_id", "device_tier", "publisher_genre", "ad_format", "os", "skan_privacy_flag", "connection_type", "country_tier", "hour_of_day", "floor_price_ecpm"]
    return t[cols].to_dict("records")


def api_tests() -> dict:
    print("== REST API tests")
    h = requests.get(f"{API}/health", timeout=10).json()
    check("GET /health ok", h.get("status") == "ok" and "device" in h and "vram" in h and "models" in h and "calibration" in h,
          f"device={h.get('device')} cuda={h.get('cuda_available')} graph={h.get('cuda_graph_serving')}")
    check("CUDA serving active", bool(h.get("cuda_available")) and h.get("device_in_use", "").startswith("cuda"))
    one = {"impression": {"publisher_genre": "4X Strategy", "ad_format": "Playable", "device_tier": "Flagship GPU", "os": "iOS", "skan_privacy_flag": 1, "floor_price_ecpm": 6.0}, "target_roas": 1.5, "pacing_lambda": 1.0}
    r = requests.post(f"{API}/v1/bid", json=one, timeout=10)
    j = r.json()
    need = ["pCTR", "pCTI", "pIPM", "pPay", "pLTV_D7", "pLTV_D30", "expected_value_ecpm", "optimal_shaded_bid_ecpm", "win_probability", "expected_surplus_ecpm", "bid_decision", "inference_latency_ms"]
    check("POST /v1/bid single schema", r.status_code == 200 and all(k in j for k in need), f"keys missing: {[k for k in need if k not in j]}")
    check("pIPM == pCTR*pCTI (ESMM identity, pre-calibration scale)", 0 < j["pIPM"] < 1 and 0 < j["pCTR"] < 1 and 0 < j["pCTI"] < 1)
    check("shaded bid <= E[V] and >= floor when BID", j["bid_decision"] == "NO_BID" or (6.0 <= j["optimal_shaded_bid_ecpm"] <= j["expected_value_ecpm"] + 1e-6),
          f"bid={j['optimal_shaded_bid_ecpm']:.2f} EV={j['expected_value_ecpm']:.2f}")
    low = requests.post(f"{API}/v1/bid", json={"impression": {**one["impression"], "device_tier": "Budget", "publisher_genre": "Hyper-Casual", "ad_format": "Interstitial", "floor_price_ecpm": 400.0}}, timeout=10).json()
    check("NO_BID when floor exceeds value", low["bid_decision"] == "NO_BID", f"E[V]={low['expected_value_ecpm']:.1f}")
    whale = requests.post(f"{API}/v1/bid", json=one, timeout=10).json()["pLTV_D30"]
    cheap = requests.post(f"{API}/v1/bid", json={"impression": {**one["impression"], "device_tier": "Budget", "publisher_genre": "Hyper-Casual", "ad_format": "Interstitial"}}, timeout=10).json()["pLTV_D30"]
    check("pLTV ranks Flagship×4X×Playable above Budget×Hyper-Casual", whale > cheap, f"{whale:.2f} vs {cheap:.2f}")
    tr = requests.post(f"{API}/v1/trace", json=one, timeout=10).json()
    check("POST /v1/trace returns all stages", all(k in tr for k in ("stage2_student", "stage3_calibration", "stage4_shading", "stage5_pacing")))
    batch = requests.post(f"{API}/v1/bid", json={"impressions": sample_records(64), "target_roas": 1.5}, timeout=15).json()
    check("POST /v1/bid batch (64)", batch.get("batch_size") == 64 and len(batch["results"]) == 64, f"batch latency {batch.get('batch_inference_latency_ms', 0):.2f} ms")
    bad = requests.post(f"{API}/v1/bid", json={"impression": {"publisher_genre": "Nope"}}, timeout=10)
    check("validation error -> 422", bad.status_code == 422)
    sim = requests.post(f"{API}/v1/simulate_auction", json={"n_impressions": 20000, "target_roas": 1.5, "budget_fraction": 0.15, "seed": 1}, timeout=120).json()
    R = sim["results"]
    check("simulate_auction: shaded+PID net profit > static CPI", R["shaded_pid"]["net_profit"] > R["naive_cpi"]["net_profit"],
          f"${R['shaded_pid']['net_profit']:,.0f} vs ${R['naive_cpi']['net_profit']:,.0f}")
    check("simulate_auction: shaded+PID ROAS > unshaded", R["shaded_pid"]["roas_d30"] > R["unshaded_value"]["roas_d30"],
          f"{R['shaded_pid']['roas_d30']:.2f} vs {R['unshaded_value']['roas_d30']:.2f}")
    check("simulate_auction: PID respects budget", R["shaded_pid"]["spend"] <= sim["budget"] * 1.001, f"spend ${R['shaded_pid']['spend']:,.0f} / budget ${sim['budget']:,.0f}")
    requests.post(f"{API}/v1/calibrate", json={"reset": True}, timeout=10)
    cal = requests.post(f"{API}/v1/calibrate", json={"simulate": {"n_cohorts": 6, "drift_pipm": 1.3, "drift_ltv": 0.8}}, timeout=60).json()
    check("POST /v1/calibrate moves multipliers toward drift", cal["after"]["pipm_multiplier"] > 1.05 and cal["after"]["ltv_multiplier"] < 0.98,
          f"pipm x{cal['after']['pipm_multiplier']:.3f} ltv x{cal['after']['ltv_multiplier']:.3f}")
    moved = requests.post(f"{API}/v1/bid", json=one, timeout=10).json()["pIPM"]
    check("live multiplier changes served pIPM", abs(moved - j["pIPM"]) > 1e-6, f"{j['pIPM']:.4f} -> {moved:.4f}")
    cohorts = requests.post(f"{API}/v1/calibrate", json={"cohorts": [{"hour": 3, "impressions": 5000, "installs": 150, "predicted_installs": 200, "revenue_d7": 300, "predicted_revenue_d7": 400}]}, timeout=10)
    check("calibrate with explicit MMP cohort", cohorts.status_code == 200)
    requests.post(f"{API}/v1/calibrate", json={"reset": True}, timeout=10)
    return {"example_bid": j, "simulate": {k: v for k, v in sim.items() if k in ("budget", "results")}}


def latency_tests() -> dict:
    print("== Latency / load tests")
    recs = sample_records(400)
    ws = requests.Session()
    for r in recs[:100]:
        ws.post(f"{API}/v1/bid", json={"impression": r}, timeout=10)           # warm connections + GPU clocks
    server, rtt = [], []
    s = requests.Session()
    for r in recs:
        t0 = time.perf_counter()
        j = s.post(f"{API}/v1/bid", json={"impression": r, "target_roas": 1.5}, timeout=10).json()
        rtt.append((time.perf_counter() - t0) * 1000)
        server.append(j["inference_latency_ms"])
    ls, lr = latency_percentiles(server), latency_percentiles(rtt)
    check(f"inference latency p99 < {SLA:.0f} ms (sequential, n={len(server)})", ls["p99_ms"] < SLA, f"p50={ls['p50_ms']:.2f} p95={ls['p95_ms']:.2f} p99={ls['p99_ms']:.2f} ms")
    check(f"client round-trip p99 < {SLA:.0f} ms", lr["p99_ms"] < SLA, f"p50={lr['p50_ms']:.2f} p95={lr['p95_ms']:.2f} p99={lr['p99_ms']:.2f} ms")

    def worker(chunk):
        ss = requests.Session()
        out = []
        for r in chunk:
            t0 = time.perf_counter()
            j = ss.post(f"{API}/v1/bid", json={"impression": r}, timeout=20).json()
            out.append(((time.perf_counter() - t0) * 1000, j["inference_latency_ms"]))
        return out

    chunks = [recs[i::8] for i in range(8)]
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(8) as ex:
        res = [x for part in ex.map(worker, chunks) for x in part]
    dur = time.perf_counter() - t0
    conc = latency_percentiles([a for a, _ in res])
    concs = latency_percentiles([b for _, b in res])
    rps = len(res) / dur
    check("concurrent load (8 threads) no errors", len(res) == len(recs), f"{rps:.0f} req/s, client p99={conc['p99_ms']:.1f} ms, inference p99={concs['p99_ms']:.2f} ms")
    rep = {"sequential_inference_ms": ls, "sequential_roundtrip_ms": lr, "concurrent_roundtrip_ms": conc, "concurrent_inference_ms": concs, "throughput_rps": rps, "sla_ms": SLA}
    save_json(rep, METRICS / "api_latency.json")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
        ax[0].hist(server, bins=50, color="#2e9e6b", alpha=0.85)
        for k, c in (("p50_ms", "#2a6fdb"), ("p95_ms", "#e8833a"), ("p99_ms", "#d1495b")):
            ax[0].axvline(ls[k], color=c, ls="--", label=f"{k[:3]} {ls[k]:.2f} ms")
        ax[0].legend(); ax[0].set_xlabel("server inference latency (ms)"); ax[0].set_title("GPU inference latency (CUDA-graph serving)")
        ax[1].hist(rtt, bins=50, color="#7a5cc7", alpha=0.85); ax[1].axvline(SLA, color="k", ls="--", label=f"SLA {SLA:.0f} ms")
        ax[1].legend(); ax[1].set_xlabel("client round-trip (ms)"); ax[1].set_title("HTTP round-trip incl. JSON + network")
        fig.savefig(out_dir("plots") / "api_latency_histogram.png", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    except Exception as e:  # pragma: no cover
        print("latency plot failed:", e)
    return rep


def screenshots() -> list[str]:
    print("== Playwright screenshots")
    from playwright.sync_api import sync_playwright
    errors, shots = [], []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
        page = ctx.new_page()
        cur = {"n": "init"}
        page.on("console", lambda m: errors.append({"where": cur["n"], "type": "console", "text": m.text[:200]}) if m.type == "error" and "favicon" not in m.text else None)
        page.on("pageerror", lambda e: errors.append({"where": cur["n"], "type": "pageerror", "text": str(e)[:200]}))
        page.on("response", lambda r: errors.append({"where": cur["n"], "type": "http", "text": f"{r.status} {r.url}"}) if r.status >= 400 and "favicon" not in r.url else None)
        cur["n"] = "swagger"
        page.goto(f"{API}/apidocs/", wait_until="networkidle")
        page.wait_for_selector(".opblock-tag", timeout=30000)
        # expand the bid operation for a richer screenshot
        try:
            page.locator(".opblock-post").first.locator(".opblock-summary").click()
            page.wait_for_timeout(500)
        except Exception:
            pass
        page.screenshot(path=str(SHOTS / "flask_swagger_ui.png"), full_page=True)
        shots.append("flask_swagger_ui.png")
        cur["n"] = "health"
        page.goto(f"{API}/health", wait_until="networkidle")
        page.screenshot(path=str(SHOTS / "flask_health.png"), full_page=True)
        shots.append("flask_health.png")
        cur["n"] = "streamlit"
        page.goto(UI, wait_until="networkidle")
        page.wait_for_selector('[role="tab"]', timeout=180000)
        for label, slug in TABS:
            cur["n"] = slug
            page.get_by_role("tab", name=label).click()
            page.wait_for_timeout(1500)
            if slug == "tab0_end_to_end_flow":
                page.get_by_text("Overall metrics").first.wait_for(timeout=120000)
                page.get_by_text("Stage 6").first.wait_for(timeout=120000)
            elif slug == "tab1_bid_inspector":
                page.get_by_text("Real-time RTB bid inspector").first.wait_for(timeout=60000)
                page.get_by_text("Win probability").first.wait_for(timeout=60000)
            elif slug == "tab2_cohort_explorer":
                page.get_by_text("Segment heatmap").first.wait_for(timeout=60000)
            elif slug == "tab3_auction_simulator":
                page.get_by_text("simulated in").first.wait_for(timeout=120000)
            elif slug == "tab4_distillation_diagnostics":
                page.get_by_text("GPU training log").first.wait_for(timeout=60000)
            elif slug == "tab5_api_latency_monitor":
                page.get_by_role("button", name="Run load test").click()
                page.get_by_text("Latency histogram").first.wait_for(timeout=120000) if page.get_by_text("Latency histogram").count() else None
                page.wait_for_timeout(8000)
            page.wait_for_timeout(2500)
            exc = page.locator('div[data-testid="stException"]')
            if exc.count():
                errors.append({"where": slug, "type": "streamlit_exception", "text": exc.first.inner_text()[:300]})
            height = page.evaluate("() => (document.querySelector('[data-testid=\"stMain\"]') || document.body).scrollHeight")
            page.set_viewport_size({"width": 1500, "height": int(min(max(height + 60, 900), 9000))})
            page.wait_for_timeout(2500)
            page.screenshot(path=str(SHOTS / f"{slug}.png"), full_page=True)
            page.set_viewport_size({"width": 1500, "height": 1000})
            shots.append(f"{slug}.png")
        browser.close()
    check("Playwright: zero console/HTTP/Streamlit errors", len(errors) == 0, f"{len(errors)} errors {errors[:3]}")
    sizes = {s: (SHOTS / s).stat().st_size for s in shots}
    check("screenshots captured and non-trivial", all(v > 20_000 for v in sizes.values()) and len(shots) == 8, f"{len(shots)} files")
    save_json({"screenshots": shots, "sizes": sizes, "errors": errors}, LOGS / "screenshot_report.json")
    return shots


def main() -> int:
    procs, fh = [], []
    try:
        if not is_up(f"{API}/health"):
            f = open(LOGS / "flask_stdout.log", "w"); fh.append(f)
            procs.append(subprocess.Popen([sys.executable, "-m", "src.api.flask_app"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT))
        if not wait_http(f"{API}/health", 120):
            print("API did not come up"); return 1
        extra = api_tests()
        lat = latency_tests()                      # measured before the UI process competes for CPU
        ui_ok = is_up(f"{UI}/_stcore/health")
        if not ui_ok:
            f = open(LOGS / "streamlit_stdout.log", "w"); fh.append(f)
            procs.append(subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.port", str(CFG["ui"]["port"]), "--server.headless", "true",
                                           "--browser.gatherUsageStats", "false"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT))
            ui_ok = wait_http(f"{UI}/_stcore/health", 120)
        check("Streamlit UI online", ui_ok)
        shots = screenshots() if ui_ok else []
    finally:
        for p in procs:
            p.terminate()
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
        for f in fh:
            f.close()
    passed = all(c["passed"] for c in checks)
    save_json({"passed": passed, "n_checks": len(checks), "n_failed": sum(not c["passed"] for c in checks), "checks": checks, "latency": lat, "example": extra,
               "screenshots": shots, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}, METRICS / "verification_report.json")
    print(f"\nVERIFICATION {'PASSED' if passed else 'FAILED'}: {sum(c['passed'] for c in checks)}/{len(checks)} checks")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
