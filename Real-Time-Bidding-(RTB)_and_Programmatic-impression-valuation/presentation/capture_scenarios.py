"""Capture one Streamlit Tab-1 screenshot per persona (scenario story) + crops of tabs 2/3/6. API + UI must be running."""
from __future__ import annotations
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
A = Path(__file__).resolve().parent / "assets"
SC = {"s1_miami_booker": "High-Intent Last-Minute Miami Booker", "s2_casual_blogger": "Casual Travel Blog Window Shopper",
      "s3_platinum_suite": "Platinum Loyalty Luxury Suite Searcher", "s4_offpeak_prospect": "Low-Margin Off-Peak Prospect"}


def settle(page):
    page.wait_for_selector('[data-testid="stApp"]', timeout=120_000)
    page.wait_for_timeout(1200)
    page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=120_000)
    page.wait_for_timeout(1800)


def main() -> None:
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True)
        page = b.new_context(viewport={"width": 1600, "height": 1500}, device_scale_factor=1.5).new_page()
        page.goto("http://127.0.0.1:8501"); settle(page)
        for key, persona in SC.items():
            page.get_by_role("button", name=persona).click(); settle(page)
            m = page.locator('[data-testid="stMetric"]').first.bounding_box()
            ch = page.locator(".js-plotly-plot").first.bounding_box()
            sb = page.locator('[data-testid="stSidebar"]').bounding_box()
            clip = {"x": m["x"] - 10, "y": m["y"] - 12, "width": 1600 - m["x"] - 30, "height": ch["y"] + ch["height"] - m["y"] + 40}
            page.screenshot(path=str(A / f"{key}.png"), clip=clip)
            page.screenshot(path=str(A / f"{key}_inputs.png"), clip={"x": m["x"] - 10, "y": m["y"] - 520, "width": 1600 - m["x"] - 30, "height": 500})
        b.close()
    S = ROOT / "output" / "screenshots"
    im = Image.open(S / "07_streamlit_tab6_end_to_end_flow.png"); w, h = im.size
    for i, (y0, y1) in enumerate([(250, 1900), (1900, 3900), (3900, 5900), (5900, h)], 1):
        im.crop((560, y0, w - 100, min(y1, h))).save(A / f"e2e_part{i}.png")
    Image.open(S / "03_streamlit_tab2_auction_strategy_arena.png").save(A / "arena.png")
    Image.open(S / "04_streamlit_tab3_batch_latency_profiler.png").save(A / "profiler.png")
    print("ok")


if __name__ == "__main__":
    main()
