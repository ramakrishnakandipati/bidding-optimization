"""Automated verification: pytest -> live Flask + Streamlit -> REST checks -> Playwright screenshots."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.device import load_config, out_dir

CFG = load_config()
API = f"http://localhost:{CFG['api']['port']}"
UI = f"http://localhost:{CFG['ui']['port']}"
SHOTS = out_dir(CFG, "screenshots")
LOGS = out_dir(CFG, "logs")
EV = {"gross_value": 640, "tier_margin_rate": 0.42, "variable_fulfillment_cost": 70, "room_or_sku_tier": "Deluxe/Mid",
      "channel": "Paid Search Non-Brand", "promo_discount_pct": 0.1, "length_of_stay_or_units": 3, "lead_time_days": 45,
      "is_refundable": 1, "is_new_customer": 1, "gclid": "Cj0KCQ-demo-click-id", "email": "guest@example.com"}
results: list[tuple[str, bool, str]] = []


def check(name, ok, info=""):
    results.append((name, bool(ok), info))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info}", flush=True)


def wait(url, timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(1)
    return False


def spawn(cmd, logname):
    f = open(LOGS / logname, "w")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    return subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, creationflags=flags), f


def shot(pg, path):
    """Streamlit scrolls inside its own container, so grow the viewport to the content height first."""
    h = pg.evaluate("(document.querySelector('[data-testid=\"stMain\"]')||document.body).scrollHeight")
    pg.set_viewport_size({"width": 1500, "height": int(min(max(h + 60, 1000), 7000))})
    pg.wait_for_timeout(1500)
    pg.screenshot(path=path)
    pg.set_viewport_size({"width": 1500, "height": 1000})


def kill(p):
    if p.poll() is None:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
        else:
            p.terminate()


def main() -> int:
    # 1. pytest
    r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=ROOT, capture_output=True, text=True)
    check("pytest tests/", r.returncode == 0, r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-200:])
    procs = []
    try:
        pa, fa = spawn([sys.executable, "-m", "src.api.app"], "flask_stdout.log"); procs.append((pa, fa))
        ps, fs = spawn([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.port", str(CFG["ui"]["port"]),
                        "--server.headless", "true"], "streamlit_stdout.log"); procs.append((ps, fs))
        check("flask up", wait(f"{API}/api/v1/health"))
        # 2. REST endpoints
        h = requests.get(f"{API}/api/v1/health").json()
        check("GET /api/v1/health", h["status"] == "ok", f"device={h['device']} model={h['serving_model']}")
        s = requests.post(f"{API}/api/v1/score/single", json=EV)
        check("POST /score/single", s.status_code == 200, f"v_bid={s.json().get('vbb_upload_value')} latency={s.json().get('latency_ms')}ms")
        b = requests.post(f"{API}/api/v1/score/batch", json={"events": [EV] * 1000, "include_events": False})
        check("POST /score/batch (1000)", b.status_code == 200, f"latency={b.json().get('latency_ms')}ms")
        b2 = requests.post(f"{API}/api/v1/score/batch", json={"events": [EV] * 10000, "include_events": False})
        check("POST /score/batch (10000)", b2.status_code == 200, f"latency={b2.json().get('latency_ms')}ms")
        for t in ("RETRACTION", "RESTATEMENT"):
            a = requests.post(f"{API}/api/v1/oci/adjustment", json={"order_id": "CNV-1", "adjustment_type": t, "restatement_value": 410.0, "gclid": "x", "conversion_time": "2025-03-01 10:00:00"})
            check(f"POST /oci/adjustment {t}", a.status_code == 200)
        t = requests.post(f"{API}/api/v1/simulate/troas", json={"gross_troas": 4.0})
        check("POST /simulate/troas", t.status_code == 200, t.json().get("recommendation", ""))
        sw = requests.get(f"{API}/apidocs/")
        check("GET /apidocs", sw.status_code == 200)
        check("422 on bad input", requests.post(f"{API}/api/v1/score/single", json={"gross_value": -1}).status_code == 422)

        # 3. Playwright screenshots
        check("streamlit up", wait(f"{UI}/_stcore/health", 180))
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            br = pw.chromium.launch(headless=True)
            pg = br.new_page(viewport={"width": 1500, "height": 1000})
            pg.goto(f"{API}/apidocs/", wait_until="networkidle"); pg.locator(".opblock").first.wait_for(timeout=30000)
            pg.screenshot(path=str(SHOTS / "00_swagger_apidocs.png"), full_page=True)
            check("screenshot swagger", True)
            pg.goto(UI, wait_until="networkidle")
            pg.wait_for_selector('[role="tab"]', timeout=90000)
            names = ["01_executive_overview", "02_live_scorer_waterfall", "03_model_diagnostics", "04_batch_signal_shaping", "05_oci_inspector", "06_end_to_end_flow_A"]
            for i, nm in enumerate(names):
                pg.locator('[role="tab"]').nth(i).click()
                pg.wait_for_timeout(4000)
                pg.locator(".js-plotly-plot, [data-testid='stJson'], [data-testid='stDataFrame']").locator("visible=true").first.wait_for(timeout=60000)
                pg.wait_for_timeout(1500)
                exc = pg.locator('[data-testid="stException"]').count()
                shot(pg, str(SHOTS / f"{nm}.png"))
                check(f"screenshot tab {i+1}", exc == 0, "no Streamlit exception" if exc == 0 else f"{exc} exception(s)")
            # end-to-end flow tab: one screenshot per flow (A-D)
            for fl, lab in (("B", "B · High cancellation"), ("C", "C · Guest upgrade"), ("D", "D · Guardrails")):
                pg.get_by_text(lab, exact=False).first.click()
                pg.wait_for_timeout(3500)
                pg.get_by_text("Flow %s overall" % fl).first.wait_for(timeout=60000)
                exc = pg.locator('[data-testid="stException"]').count()
                shot(pg, str(SHOTS / f"06_end_to_end_flow_{fl}.png"))
                check(f"screenshot e2e flow {fl}", exc == 0, "no Streamlit exception" if exc == 0 else f"{exc} exception(s)")
            br.close()
    except Exception as e:  # noqa
        check("verification run", False, repr(e))
    finally:
        for p, f in procs:
            kill(p); f.close()
    bad = [r for r in results if not r[1]]
    print(f"\n{len(results)-len(bad)}/{len(results)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
