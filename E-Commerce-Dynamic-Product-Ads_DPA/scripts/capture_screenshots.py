"""Launch Flask + Streamlit, drive them with headless Playwright, assert zero console/HTTP errors, save PNGs.

Usage:  python scripts/capture_screenshots.py
Outputs: output/screenshots/*.png and output/logs/screenshot_report.json (exit code 1 on any error)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.gpu_utils import load_config, out_dir  # noqa: E402

CFG = load_config()
API = f"http://{CFG['api']['host']}:{CFG['api']['port']}"
UI = f"http://127.0.0.1:{CFG['ui']['port']}"
SHOTS = out_dir("screenshots")
LOGS = out_dir("logs")
TABS = ["0. End-to-End Flow", "1. Live RTB Bid Simulator", "2. Catalog Economics & Revenue Traps", "3. Model Performance & GPU Telemetry",
        "4. Feed Enrichment & CAPI", "5. Auction Counterfactual Simulator"]
SLUGS = ["tab0_end_to_end_flow", "tab1_bid_simulator", "tab2_catalog_economics", "tab3_model_performance", "tab4_feed_enrichment", "tab5_auction_simulator"]


def wait_http(url: str, timeout: float = 180.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"timeout waiting for {url}")


def main() -> int:
    from playwright.sync_api import sync_playwright

    env_flask = open(LOGS / "flask_stdout.log", "w")
    env_ui = open(LOGS / "streamlit_stdout.log", "w")
    flask_p = subprocess.Popen([sys.executable, "-m", "src.api.flask_app"], cwd=ROOT, stdout=env_flask, stderr=subprocess.STDOUT)
    ui_p = None
    errors: list[dict] = []
    shots: list[str] = []
    try:
        wait_http(f"{API}/health")
        ui_p = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.port", str(CFG["ui"]["port"]),
                                 "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                                cwd=ROOT, stdout=env_ui, stderr=subprocess.STDOUT)
        wait_http(f"{UI}/_stcore/health")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            ctx = browser.new_context(viewport={"width": 1500, "height": 2500})
            page = ctx.new_page()
            current = {"name": "init"}

            def on_console(msg):
                if msg.type == "error":
                    errors.append({"where": current["name"], "type": "console", "text": msg.text[:300]})

            page.on("console", on_console)
            page.on("pageerror", lambda e: errors.append({"where": current["name"], "type": "pageerror", "text": str(e)[:300]}))
            page.on("response", lambda r: errors.append({"where": current["name"], "type": "http", "text": f"{r.status} {r.url}"})
                    if r.status >= 400 and "favicon" not in r.url else None)

            # ---- Flask: Swagger UI + endpoints
            current["name"] = "swagger"
            page.goto(f"{API}/apidocs/", wait_until="networkidle")
            page.wait_for_selector(".opblock-tag", timeout=30000)
            page.screenshot(path=str(SHOTS / "flask_swagger_ui.png"), full_page=True)
            shots.append("flask_swagger_ui.png")
            for path, name in [("/health", "flask_health.png"), ("/api/v1/metrics", "flask_metrics.png")]:
                current["name"] = path
                page.goto(f"{API}{path}", wait_until="networkidle")
                page.screenshot(path=str(SHOTS / name), full_page=True)
                shots.append(name)
            r = requests.post(f"{API}/api/v1/bid", json={"user_profile": {"persona": "luxury_buyer"}, "auction_context": {"floor_cpm": 8}}, timeout=30)
            assert r.status_code == 200 and r.json()["bid_decision"] in ("BID", "NO_BID"), r.text
            (LOGS / "sample_bid_response.json").write_text(json.dumps(r.json(), indent=2))

            # ---- Streamlit: every tab
            current["name"] = "streamlit"
            page.goto(UI, wait_until="networkidle")
            page.wait_for_selector('[role="tab"]', timeout=180000)
            for label, slug in zip(TABS, SLUGS):
                current["name"] = slug
                page.get_by_role("tab", name=label).click()
                page.wait_for_timeout(1500)
                if slug == "tab0_end_to_end_flow":
                    page.get_by_text("Overall metrics", exact=True).last.wait_for(timeout=90000)
                    page.wait_for_timeout(2500)
                if slug == "tab1_bid_simulator":
                    page.get_by_text("Profit-Aware DPA").first.wait_for(timeout=60000)
                    # interact: switch persona to Bargain Hunter, capture second state
                    page.get_by_role("tab", name=label).click()
                    sel = page.locator('[data-testid="stSelectbox"]:visible').first
                    sel.click()
                    page.get_by_role("option", name="Bargain Hunter").click()
                    page.wait_for_timeout(2500)
                    page.get_by_text("Why the carousels differ").wait_for(timeout=60000)
                    page.screenshot(path=str(SHOTS / "tab1_bid_simulator_bargain_hunter.png"), full_page=True)
                    shots.append("tab1_bid_simulator_bargain_hunter.png")
                    sel.click()
                    page.get_by_role("option", name="High-Intent Luxury Buyer").click()
                    page.wait_for_timeout(2500)
                elif slug == "tab4_feed_enrichment":
                    page.get_by_text("Sanitised output (safe to send)").wait_for(timeout=60000)
                    page.get_by_text("Google Enhanced Conversions", exact=True).last.click()
                    page.wait_for_timeout(2500)
                elif slug == "tab5_auction_simulator":
                    page.get_by_text("Net profit - Profit-Aware").wait_for(timeout=60000)
                elif slug == "tab3_model_performance":
                    page.get_by_text("Held-out test metrics").wait_for(timeout=60000)
                elif slug == "tab2_catalog_economics":
                    page.get_by_text("Catalog unit economics").wait_for(timeout=60000)
                page.wait_for_timeout(2500)
                exc = page.locator('div[data-testid="stException"]')
                if exc.count():
                    errors.append({"where": slug, "type": "streamlit_exception", "text": exc.first.inner_text()[:300]})
                height = page.evaluate("() => (document.querySelector('[data-testid=\"stMain\"]') || document.body).scrollHeight")
                page.set_viewport_size({"width": 1500, "height": int(min(max(height + 80, 1400), 14000))})
                page.wait_for_timeout(2500)
                page.screenshot(path=str(SHOTS / f"{slug}.png"), full_page=True)
                page.set_viewport_size({"width": 1500, "height": 2500})
                shots.append(f"{slug}.png")
            browser.close()
    finally:
        for p in (ui_p, flask_p):
            if p is not None:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
        env_flask.close()
        env_ui.close()
    report = {"screenshots": shots, "n_errors": len(errors), "errors": errors}
    (LOGS / "screenshot_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
