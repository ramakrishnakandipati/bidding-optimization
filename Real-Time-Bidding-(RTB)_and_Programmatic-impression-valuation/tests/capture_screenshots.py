"""Playwright (headless Chromium) capture of Flask Swagger UI + all 6 Streamlit tabs.

Fails (exit 1) on any console error / uncaught page error. Expects the API and Streamlit to be running.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "output" / "screenshots"
TABS = [
    ("02_streamlit_tab1_live_bid_inspector.png", "1 · Live Bid Inspector"),
    ("03_streamlit_tab2_auction_strategy_arena.png", "2 · Auction Strategy Arena"),
    ("04_streamlit_tab3_batch_latency_profiler.png", "3 · Batch & Latency Profiler"),
    ("05_streamlit_tab4_diagnostics_and_visuals.png", "4 · Diagnostics Gallery"),
    ("06_streamlit_tab5_architecture_playground.png", "5 · Architecture Playground"),
    ("07_streamlit_tab6_end_to_end_flow.png", "6 · End-to-End Flow"),
]
BENIGN = ("favicon", "/_stcore/", "Download the React DevTools")


def settle(page: Page, timeout: int = 120_000) -> None:
    page.wait_for_selector('[data-testid="stApp"]', timeout=timeout)
    page.wait_for_timeout(1500)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=timeout)
    page.wait_for_timeout(1500)


def shoot(page: Page, name: str) -> None:
    h = page.evaluate("() => { const m = document.querySelector('[data-testid=\"stMain\"]'); return m ? m.scrollHeight : document.body.scrollHeight; }")
    page.set_viewport_size({"width": 1600, "height": int(min(max(h + 80, 900), 9000))})
    page.wait_for_timeout(1200)
    page.screenshot(path=str(SHOTS / name), full_page=True)
    print("saved", name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:5000")
    ap.add_argument("--ui", default="http://127.0.0.1:8501")
    a = ap.parse_args()
    SHOTS.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1600, "height": 1000}, device_scale_factor=1.5)
        page = ctx.new_page()
        page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" and not any(b in m.text for b in BENIGN) else None)
        page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        page.goto(a.api + "/apidocs/", wait_until="networkidle")
        page.wait_for_selector(".swagger-ui .opblock", timeout=30_000)
        for sel in page.query_selector_all(".opblock-tag"):  # expand tag groups
            try:
                if sel.get_attribute("data-is-open") == "false":
                    sel.click()
            except Exception:
                pass
        page.wait_for_timeout(800)
        page.screenshot(path=str(SHOTS / "01_flask_swagger_api.png"), full_page=True)
        print("saved 01_flask_swagger_api.png")
        page.goto(a.ui, wait_until="domcontentloaded")
        settle(page)
        for fname, label in TABS:
            page.get_by_role("tab", name=label).click()
            page.wait_for_timeout(800)
            settle(page)
            if label.startswith("4"):
                page.wait_for_timeout(2500)  # images decode
            shoot(page, fname)
            page.set_viewport_size({"width": 1600, "height": 1000})
        exc = page.query_selector_all('[data-testid="stException"]')
        if exc:
            errors.append(f"{len(exc)} Streamlit exception element(s) rendered")
        browser.close()
    if errors:
        print("ERRORS:\n" + "\n".join(errors), file=sys.stderr)
        return 1
    print("zero console/runtime errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
