"""End-to-end verification: launch Flask + Streamlit, hit the API, capture screenshots with headless Playwright."""
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.bidding.presets import PRESETS, EXPECTED  # noqa: E402
from src.utils.config import load_config, out_dir  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

log = get_logger("verify")


def free_port(preferred):
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=3).status_code < 500:
                return True
        except requests.RequestException:
            pass
        time.sleep(1)
    return False


def kill_tree(p):
    if p.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        os.killpg(os.getpgid(p.pid), signal.SIGTERM)


def settle(page, ms=1500):
    page.wait_for_timeout(300)
    try:
        page.wait_for_function("() => !document.querySelector('[data-testid=\"stStatusWidget\"]')", timeout=60000)
    except Exception:
        pass
    page.wait_for_timeout(ms)


def shot(page, path):
    """Full-page capture: Streamlit scrolls inside a container, so grow the viewport to the content height."""
    h = page.evaluate("""() => { const c = document.querySelector('[data-testid="stMainBlockContainer"]');
                                 return c ? c.getBoundingClientRect().bottom + window.scrollY + 120 : document.body.scrollHeight; }""")
    page.set_viewport_size({"width": 1600, "height": int(min(max(h, 900), 7000))})
    page.wait_for_timeout(800)
    page.screenshot(path=str(path), full_page=True)
    log.info(f"screenshot {path.name} ({path.stat().st_size // 1024} KB)")
    page.set_viewport_size({"width": 1600, "height": 1000})


def main():
    cfg = load_config()
    shots = out_dir(cfg, "screenshots")
    api_port, ui_port = free_port(cfg["api"]["port"]), free_port(cfg["ui"]["port"])
    api_url, ui_url = f"http://127.0.0.1:{api_port}", f"http://127.0.0.1:{ui_port}"
    kw = dict(cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if os.name == "nt":
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    logs = out_dir(cfg, "logs")
    procs = []
    ok = True
    try:
        env = {**os.environ, "UPLIFT_API_URL": api_url, "PYTHONIOENCODING": "utf-8"}
        flask_log = open(logs / "flask_stdout.log", "w", encoding="utf-8")
        st_log = open(logs / "streamlit_stdout.log", "w", encoding="utf-8")
        api = subprocess.Popen([sys.executable, "-c",
                                f"from src.api.app import app, get_engine; get_engine(); app.run(host='127.0.0.1', port={api_port}, threaded=True)"],
                               env=env, **{**kw, "stdout": flask_log, "stderr": subprocess.STDOUT})
        procs.append(api)
        ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.port", str(ui_port),
                               "--server.headless", "true", "--browser.gatherUsageStats", "false"],
                              env=env, **{**kw, "stdout": st_log, "stderr": subprocess.STDOUT})
        procs.append(ui)
        assert wait_http(f"{api_url}/health"), "Flask API did not start"
        assert wait_http(f"{ui_url}/_stcore/health"), "Streamlit did not start"
        log.info(f"API {api_url} | UI {ui_url}")

        h = requests.get(f"{api_url}/health", timeout=10).json()
        assert h["models_ready"], "models not trained"
        log.info(f"/health OK: serving={h['serving_model']} gpu={h['gpu']}")
        for (name, feats), exp in zip(PRESETS.items(), EXPECTED):
            r = requests.post(f"{api_url}/api/v1/bid", json={**feats, "allow_holdout": False}, timeout=10).json()
            assert r["decision"] == exp, f"{name}: expected {exp}, got {r['decision']}"
            log.info(f"/api/v1/bid {name} -> {r['decision']} ({r['latency_ms']:.1f} ms)")

        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            br = pw.chromium.launch(headless=True)
            page = br.new_page(viewport={"width": 1600, "height": 1000})
            page.goto(f"{api_url}/apidocs/", wait_until="networkidle")
            page.wait_for_selector(".opblock", timeout=30000)
            for blk in page.query_selector_all(".opblock-summary")[:5]:
                try:
                    blk.click()
                except Exception:
                    pass
            page.wait_for_timeout(800)
            page.screenshot(path=str(shots / "01_swagger_api_docs.png"), full_page=True)
            log.info("screenshot 01_swagger_api_docs.png")

            page.goto(ui_url, wait_until="networkidle")
            page.wait_for_selector('[role="tab"]', timeout=60000)
            settle(page, 3000)
            tab = lambda n: page.get_by_role("tab", name=n)
            shot(page, shots / "02_tab1_overview.png")
            tab("2 · Data & Features").click(); settle(page, 2500)
            shot(page, shots / "03_tab2_feature_viz.png")
            tab("3 · Models & Qini").click(); settle(page, 2500)
            shot(page, shots / "04_tab3_qini_eval.png")
            tab("4 · Live Bid Simulator").click(); settle(page)
            labels = {"SUPPRESS_SURE_THING": "High-Intent Cart Abandoner", "BID": "Lapsed Window Shopper",
                      "BLOCK_SLEEPING_DOG": "Over-Exposed Fatigued User", "NO_BID": "Cold Low-Intent Visitor"}
            for exp in ["SUPPRESS_SURE_THING", "BLOCK_SLEEPING_DOG", "NO_BID", "BID"]:
                page.get_by_role("button", name=labels[exp]).first.click()
                settle(page, 1200)
                page.locator("h3").filter(has_text=exp).first.wait_for(state="visible", timeout=20000)
                log.info(f"UI preset -> {exp} rendered")
            shot(page, shots / "05_tab4_live_bidder.png")
            tab("5 · Policy Simulator").click(); settle(page)
            page.get_by_role("button", name="Run simulation").click()
            page.get_by_text("Incremental conv. change").first.wait_for(state="visible", timeout=60000)
            settle(page, 1500)
            shot(page, shots / "06_tab5_policy_sim.png")
            tab("6 · End-to-End Flow").click(); settle(page, 2000)
            for fid, nm in [("A", "persuadable_bid"), ("B", "sure_thing_suppress"), ("C", "sleeping_dog_block"),
                            ("D", "lost_cause_no_bid"), ("E", "ghost_holdout")]:
                page.locator("label").filter(has_text=f"{fid} · ").first.click()
                settle(page, 1500)
                page.get_by_text(f"Flow {fid} overall").first.wait_for(state="visible", timeout=30000)
                shot(page, shots / f"07_tab6_flow_{fid}_{nm}.png")
            br.close()
        fr = requests.get(f"{api_url}/api/v1/flows", timeout=10).json()
        assert len(fr["flows"]) == 5 and all(len(f["examples"]) >= 2 for f in fr["flows"]), "flow report incomplete"
        log.info(f"/api/v1/flows OK: {fr['overall']['examples']} examples, checks {fr['overall']['checks_passed']}/{fr['overall']['checks_total']}")
        log.info("E2E verification PASSED")
    except Exception as e:
        ok = False
        log.error(f"E2E verification FAILED: {e!r}")
    finally:
        for p in procs:
            kill_tree(p)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
