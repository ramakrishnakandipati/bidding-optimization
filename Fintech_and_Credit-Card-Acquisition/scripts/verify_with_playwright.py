"""Headless-browser verification: Swagger UI, /health, POST /api/v1/bid and all 5 Streamlit tabs -> output/screenshots/."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "output" / "screenshots"
METRICS = ROOT / "output" / "metrics"
BID = {"publisher_category": "Travel_Rewards", "ssp_id": "ssp_alpha", "ad_slot_position": "above_fold", "content_credit_intent_score": 0.72,
       "device_tier": "high", "os_type": "ios", "hour_of_day": 20, "clean_room_match_flag": 1, "in_market_travel_propensity": 0.65,
       "estimated_liquidity_bucket": "high"}
TABS = [("1 · Live Bid Simulator", "Live RTB bid request", "tab1_live_bid_simulator.png"),
        ("2 · Adverse Selection Replay", "Naive CPA bidder", "tab2_adverse_selection_replay.png"),
        ("3 · Model Diagnostics", "Reliability", "tab3_model_diagnostics.png"),
        ("4 · Supply Quality & Circuit Breaker", "Supply quality", "tab4_circuit_breaker.png"),
        ("5 · Fair Lending (ECOA)", "Feature exclusion", "tab5_fair_lending_ecoa.png"),
        ("6 · End-to-End Flow", "Overall system metrics", "tab6_end_to_end_flow.png")]


def wait_http(url: str, timeout: float = 120) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=3).status_code < 500:
                return True
        except requests.RequestException:
            pass
        time.sleep(1.0)
    return False


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:5000")
    ap.add_argument("--ui", default="http://127.0.0.1:8501")
    a = ap.parse_args()
    SHOTS.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))

    check("API reachable", wait_http(a.api + "/health", 120))
    check("Streamlit reachable", wait_http(a.ui + "/_stcore/health", 120))
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        ctx = browser.new_context(viewport={"width": 1600, "height": 1000})
        page = ctx.new_page()

        # --- Swagger UI
        page.goto(a.api + "/apidocs/", wait_until="networkidle")
        page.wait_for_selector(".swagger-ui .opblock", timeout=30000)
        n_ops = page.locator(".opblock").count()
        check("Swagger UI lists endpoints", n_ops >= 5, f"{n_ops} operations")
        page.locator("#operations-serving-post_api_v1_bid .opblock-summary").first.click()
        page.wait_for_timeout(500)
        page.screenshot(path=str(SHOTS / "swagger_apidocs.png"), full_page=True)

        # --- /health
        h = ctx.request.get(a.api + "/health").json()
        check("/health ok + model loaded", h.get("status") == "ok" and all(h["model_loaded"].values()), f"gpu={h.get('gpu_device_name')} cuda={h.get('cuda_available')}")
        page.goto(a.api + "/health")
        page.screenshot(path=str(SHOTS / "health.png"), full_page=True)

        # --- POST /api/v1/bid
        r = ctx.request.post(a.api + "/api/v1/bid", data=json.dumps(BID), headers={"Content-Type": "application/json"})
        j = r.json()
        need = {"pCTR", "pCVR", "pApproval", "expected_bounty", "gross_ev_cpm", "optimal_shaded_bid_cpm", "final_paced_bid_cpm", "win_probability", "bid_decision", "inference_latency_ms"}
        check("POST /api/v1/bid schema", r.status == 200 and need <= set(j), f"decision={j.get('bid_decision')}")
        check("bid latency < 15ms SLA", j.get("inference_latency_ms", 99) < 15, f"{j.get('inference_latency_ms')} ms")
        sub = ctx.request.post(a.api + "/api/v1/bid", data=json.dumps({**BID, "publisher_category": "Cash_Advance_Subprime", "estimated_liquidity_bucket": "low", "clean_room_match_flag": 0}),
                               headers={"Content-Type": "application/json"}).json()
        check("subprime trap is dropped", sub.get("bid_decision") == "DROP_UNPROFITABLE", f"pApproval={sub.get('pApproval'):.3f} EV={sub.get('gross_ev_cpm'):.2f}")
        bad = ctx.request.post(a.api + "/api/v1/bid", data=json.dumps({"publisher_category": "bogus"}), headers={"Content-Type": "application/json"})
        check("validation error returns 422", bad.status == 422)
        (ROOT / "output" / "logs").mkdir(parents=True, exist_ok=True)
        (ROOT / "output" / "logs" / "sample_bid_response.json").write_text(json.dumps({"request": BID, "response": j}, indent=2))
        page.set_content("<html><body style='font-family:ui-monospace,Consolas,monospace;padding:20px;background:#fafafa'>"
                         f"<h3>POST /api/v1/bid</h3><pre>{json.dumps(BID, indent=2)}</pre><h3>200 OK</h3><pre>{json.dumps(j, indent=2)}</pre></body></html>")
        page.screenshot(path=str(SHOTS / "api_bid_response.png"), full_page=True)

        # --- Streamlit tabs
        up = ctx.new_page()
        up.set_viewport_size({"width": 1700, "height": 2300})
        up.goto(a.ui, wait_until="domcontentloaded")
        up.get_by_role("tab").first.wait_for(timeout=90000)
        for name, marker, fn in TABS:
            up.set_viewport_size({"width": 1700, "height": 3600 if fn.startswith("tab6") else 2300})
            up.get_by_role("tab", name=name).click()
            try:
                up.get_by_text(marker).first.wait_for(timeout=60000)
                up.wait_for_timeout(2500)
                ok = True
            except Exception as exc:  # noqa: BLE001
                ok = False
                print("   wait failed:", exc)
            if fn.startswith("tab4"):
                up.get_by_role("button", name="Inject bot").click()
                up.wait_for_timeout(3500)
                ok = ok and up.get_by_text("THROTTLED_CIRCUIT_BREAKER").first.is_visible()
                up.get_by_role("button", name="Reset breaker").click()
                up.wait_for_timeout(1500)
                up.get_by_role("button", name="Inject bot").click()
                up.wait_for_timeout(3000)
            if fn.startswith("tab6"):                       # capture every flow scenario for the docs
                for flow, label in (("A", "Prime impression"), ("B", "Subprime CPA trap"), ("C", "Supply-quality breaker"), ("D", "pacing pressure")):
                    up.locator("label", has_text=label).first.click()
                    up.wait_for_timeout(3000)
                    up.screenshot(path=str(SHOTS / f"tab6_flow_{flow}.png"), full_page=True)
                up.locator("label", has_text="Prime impression").first.click()
                up.wait_for_timeout(2500)
            exc_ = up.locator("[data-testid='stException']").count()
            up.screenshot(path=str(SHOTS / fn), full_page=True)
            if fn.startswith("tab4"):                       # leave the live breaker clean for the following tabs
                up.get_by_role("button", name="Reset breaker").click()
                up.wait_for_timeout(1500)
            check(f"Streamlit tab '{name}' renders", ok and exc_ == 0, f"exceptions={exc_}")
        # restore breaker for subsequent runs
        up.get_by_role("tab", name=TABS[3][0]).click()
        up.get_by_role("button", name="Reset breaker").click()
        up.wait_for_timeout(1000)
        browser.close()

    passed = all(c["passed"] for c in checks)
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "verification_report.json").write_text(json.dumps({"passed": passed, "checks": checks, "screenshots": sorted(p.name for p in SHOTS.glob("*.png"))}, indent=2))
    print("ALL CHECKS PASSED" if passed else "SOME CHECKS FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
