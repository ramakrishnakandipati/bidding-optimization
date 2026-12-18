"""Start Flask API + Streamlit in the background, verify /apidocs and all 5 Streamlit tabs in headless Chromium
(no console/runtime errors), save full-page screenshots to output/screenshots/, then terminate both servers."""
from __future__ import annotations
import json, subprocess, sys, time
from pathlib import Path
import requests
from playwright.sync_api import sync_playwright

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.gpu_utils import OUT, load_config

CFG = load_config()
API = f"http://{CFG['api']['host']}:{CFG['api']['port']}"
UI = f"http://127.0.0.1:{CFG['ui']['port']}"
SHOTS = OUT / "screenshots"; SHOTS.mkdir(parents=True, exist_ok=True)
TABS = ["1 · Live Bid & Parity Simulator", "2 · Elasticity & Load Factor Explorer", "3 · Price-Parity Matrix",
        "4 · Batch Optimizer & Circuit Breaker", "5 · Backtest & Diagnostics", "6 · End-to-End Flows"]
SLUG = ["tab1_live_bid_parity", "tab2_elasticity_load_factor", "tab3_parity_matrix", "tab4_batch_circuit_breaker", "tab5_backtest_diagnostics", "tab6_flows_overview"]
FLOW_TABS = [("A · Throttle (near-full)", "tab6_flow_A_throttle"), ("B · Boost (distressed)", "tab6_flow_B_boost"), ("C · Suppress (undercut)", "tab6_flow_C_suppress"),
             ("D · Standard (healthy)", "tab6_flow_D_standard"), ("E · Live breaker", "tab6_flow_E_live_breaker"), ("Overall metrics", "tab6_overall_metrics")]
IGNORE = ("favicon", "Failed to load resource: the server responded with a status of 404")   # benign


def wait_http(url, timeout=180):
    t = time.time()
    while time.time() - t < timeout:
        try:
            if requests.get(url, timeout=2).status_code < 500: return True
        except Exception:
            time.sleep(1)
    return False


def stop(proc):
    if proc.poll() is None:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        else:
            proc.terminate()
        try: proc.wait(timeout=15)
        except Exception: proc.kill()


def main() -> int:
    logs = OUT / "logs"; logs.mkdir(parents=True, exist_ok=True)
    flask_out = open(logs / "flask_stdout.log", "w"); st_out = open(logs / "streamlit_stdout.log", "w")
    api_p = subprocess.Popen([sys.executable, "-m", "src.api.app"], cwd=ROOT, stdout=flask_out, stderr=subprocess.STDOUT)
    ui_p = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.port", str(CFG["ui"]["port"]),
                             "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT, stdout=st_out, stderr=subprocess.STDOUT)
    failures, report = [], {}
    try:
        assert wait_http(f"{API}/health"), "Flask API did not start"
        assert wait_http(f"{UI}/_stcore/health"), "Streamlit did not start"
        h = requests.get(f"{API}/health").json(); report["health"] = h; print("API health:", h["status"], h["device"], h["gpu_name"])
        with sync_playwright() as p:
            br = p.chromium.launch(); ctx = br.new_context(viewport={"width": 1600, "height": 1000}); page = ctx.new_page()
            errors = []
            page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" and not any(i in m.text for i in IGNORE) else None)
            page.on("pageerror", lambda e: errors.append(f"pageerror @ {page.url}: {e}"))

            # ---- Swagger
            page.goto(f"{API}/apidocs/", wait_until="networkidle"); page.wait_for_selector(".swagger-ui .opblock", timeout=30000)
            page.wait_for_timeout(500)
            ops = page.locator(".opblock").count()
            txt = page.inner_text(".swagger-ui") + " ".join(page.locator(".opblock-summary-path").all_inner_texts())
            txt = txt.replace("\u200b", "")
            for need in ("/health", "/api/v1/bid/single", "/api/v1/bid/batch", "/api/v1/webhook/inventory-alert", "/api/v1/metrics/summary"):
                if need not in txt: failures.append(f"swagger missing {need}")
            page.set_viewport_size({"width": 1400, "height": 1500}); page.screenshot(path=str(SHOTS / "swagger_apidocs.png"), full_page=True)
            print(f"/apidocs OK ({ops} operations)"); report["swagger_operations"] = ops

            # ---- Streamlit
            page.set_viewport_size({"width": 1600, "height": 2600})
            page.goto(UI, wait_until="networkidle"); page.wait_for_selector('[role="tab"]', timeout=120000)
            for name, slug in zip(TABS, SLUG):
                page.get_by_role("tab", name=name).click()
                page.wait_for_timeout(2500)
                page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=120000)
                page.wait_for_timeout(1500)
                exc = page.locator('[data-testid="stException"]').count()
                if exc: failures.append(f"{name}: {exc} Streamlit exception block(s): {page.locator('[data-testid=stException]').first.inner_text()[:300]}")
                plots = page.locator(".js-plotly-plot, [data-testid='stImage']").count()
                page.screenshot(path=str(SHOTS / f"streamlit_{slug}.png"), full_page=True)
                print(f"{name}: exceptions={exc} charts/images={plots}"); report[slug] = {"exceptions": exc, "charts": plots}
            # tab-6: every flow + overall metrics (taller viewport so the full page is captured)
            page.set_viewport_size({"width": 1700, "height": 4600})
            page.get_by_role("tab", name=TABS[5]).click(); page.wait_for_timeout(2500)
            for name, slug in FLOW_TABS:
                page.get_by_role("tab", name=name, exact=True).click(); page.wait_for_timeout(2500)
                page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=120000); page.wait_for_timeout(1200)
                exc = page.locator('[data-testid="stException"]').count()
                if exc: failures.append(f"tab6 {name}: {exc} Streamlit exception block(s)")
                if name != "Overall metrics" and page.get_by_text("Example 2").count() == 0: failures.append(f"tab6 {name}: example blocks missing")
                if name == "Overall metrics" and page.get_by_text("Stage checks passed").count() == 0: failures.append("tab6 overall metrics missing")
                page.screenshot(path=str(SHOTS / f"streamlit_{slug}.png"), full_page=True)
                print(f"Tab 6 / {name}: exceptions={exc}"); report[slug] = {"exceptions": exc}
            page.set_viewport_size({"width": 1600, "height": 2600})
            # tab-4 interactivity: fire webhook button & download button present
            page.get_by_role("tab", name=TABS[3]).click(); page.wait_for_timeout(1500)
            if page.get_by_text("Download bid schedule CSV").count() == 0: failures.append("tab4: download button missing")
            page.get_by_role("button", name="Fire inventory-alert webhook").click(); page.wait_for_timeout(3000)
            if page.locator('[data-testid="stException"]').count(): failures.append("tab4: exception after webhook click")
            page.screenshot(path=str(SHOTS / "streamlit_tab4_after_webhook.png"), full_page=True)
            if errors: failures += errors
            report["console_errors"] = errors
            br.close()
    except Exception as e:
        failures.append(f"fatal: {e!r}")
    finally:
        stop(ui_p); stop(api_p); flask_out.close(); st_out.close()
    report["failures"] = failures
    (OUT / "metrics" / "playwright_report.json").write_text(json.dumps(report, indent=2, default=str))
    if failures:
        print("FAILURES:"); [print(" -", f) for f in failures]; return 1
    print("ALL CHECKS PASSED — screenshots in", SHOTS); return 0


if __name__ == "__main__":
    sys.exit(main())
