"""Launch Flask API + Streamlit UI, drive them with headless Playwright, save screenshots to output/screenshots/."""
import os, re, subprocess, sys, time
from pathlib import Path
import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.device import load_config  # noqa: E402

CFG = load_config()
API_PORT, UI_PORT = CFG["api"]["port"], CFG["ui"]["port"]
API, UI = f"http://127.0.0.1:{API_PORT}", f"http://127.0.0.1:{UI_PORT}"
SHOTS = ROOT / CFG["paths"]["screenshots"]; SHOTS.mkdir(parents=True, exist_ok=True)
LOGS = ROOT / CFG["paths"]["logs"]; LOGS.mkdir(parents=True, exist_ok=True)


def wait_for(url, timeout=180, ok=lambda r: r.status_code == 200):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if ok(requests.get(url, timeout=3)): return True
        except Exception: pass
        time.sleep(1.0)
    raise TimeoutError(f"not ready: {url}")


def kill_tree(p):
    if p.poll() is None:
        if os.name == "nt": subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
        else: p.terminate()


def main():
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    procs = []
    try:
        procs.append(subprocess.Popen([sys.executable, "-m", "src.api.app"], cwd=ROOT, env=env, creationflags=flags,
                                      stdout=open(LOGS / "flask_stdout.log", "w"), stderr=subprocess.STDOUT))
        procs.append(subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.port", str(UI_PORT), "--server.headless", "true",
                                       "--browser.gatherUsageStats", "false", "--server.fileWatcherType", "none"], cwd=ROOT, env=env, creationflags=flags,
                                      stdout=open(LOGS / "streamlit_stdout.log", "w"), stderr=subprocess.STDOUT))
        wait_for(f"{API}/health"); wait_for(f"{UI}/_stcore/health"); print("servers ready")
        with sync_playwright() as pw:
            br = pw.chromium.launch(headless=True)
            # ---------------- Swagger
            ctx = br.new_context(viewport={"width": 1500, "height": 1000}, device_scale_factor=2); pg = ctx.new_page()
            pg.goto(f"{API}/apidocs/"); pg.wait_for_selector(".opblock-summary", timeout=60000); pg.wait_for_timeout(800)
            pg.screenshot(path=str(SHOTS / "01_swagger_overview.png"), full_page=True)
            ops = pg.locator(".opblock-summary-post")
            ops.filter(has_text="/api/v1/pacing/step").first.click(); pg.wait_for_timeout(500)
            pg.locator("button.try-out__btn").first.click(); pg.wait_for_timeout(300)
            pg.locator("button.execute").first.click(); pg.wait_for_selector(".responses-table.live-responses-table", timeout=60000); pg.wait_for_timeout(800)
            pg.screenshot(path=str(SHOTS / "02_swagger_pacing_step_executed.png"), full_page=True)
            pg.close(); ctx.close()
            # ---------------- Streamlit
            ctx = br.new_context(viewport={"width": 1650, "height": 2300}, device_scale_factor=1.5); pg = ctx.new_page()
            pg.goto(UI); pg.wait_for_selector("[role=tab]", timeout=120000)
            pg.wait_for_selector("text=Saved evaluation charts", timeout=120000); pg.wait_for_timeout(3500)
            tabs = pg.locator("[role=tab]")
            pg.screenshot(path=str(SHOTS / "03_streamlit_tab1_overview.png"), full_page=True)
            tabs.nth(1).click(); pg.wait_for_selector("text=24h opportunity", timeout=60000); pg.wait_for_timeout(2500)
            pg.screenshot(path=str(SHOTS / "04_streamlit_tab2_curves.png"), full_page=True)
            tabs.nth(2).click(); pg.get_by_role("button", name="Run GPU solver").click()
            pg.wait_for_selector("text=KKT optimality check", timeout=120000); pg.wait_for_timeout(3000)
            pg.screenshot(path=str(SHOTS / "05_streamlit_tab3_optimizer.png"), full_page=True)
            tabs.nth(3).click(); pg.wait_for_timeout(1200)
            pg.get_by_role("button", name="Run 24h simulation").click()
            pg.wait_for_selector("text=Cumulative spend vs ideal", timeout=120000); pg.wait_for_timeout(3000)
            pg.screenshot(path=str(SHOTS / "06_streamlit_tab4_pacing_baseline.png"), full_page=True)
            pg.get_by_text("Inject Morning CPC Spike").first.click(); pg.wait_for_timeout(800)
            pg.get_by_role("button", name="Run 24h simulation").click(); pg.wait_for_timeout(6000)
            pg.screenshot(path=str(SHOTS / "07_streamlit_tab4_pacing_cpc_spike.png"), full_page=True)
            tabs.nth(4).click(); pg.wait_for_timeout(1200)
            pg.get_by_role("button", name="Send request").click(); pg.wait_for_selector("text=HTTP 200", timeout=60000); pg.wait_for_timeout(2000)
            pg.screenshot(path=str(SHOTS / "08_streamlit_tab5_api_playground.png"), full_page=True)
            # ---- Tab 6: end-to-end flows
            tabs.nth(5).click(); pg.wait_for_selector("text=Stage checks", timeout=60000); pg.wait_for_timeout(2500)
            pg.screenshot(path=str(SHOTS / "09_streamlit_tab6_flow_A_steady.png"), full_page=True)
            for fid, name in (("B", "10_streamlit_tab6_flow_B_cpc_spike"), ("C", "11_streamlit_tab6_flow_C_tight_budget"), ("D", "12_streamlit_tab6_flow_D_budget_shock"), ("E", "13_streamlit_tab6_flow_E_breaker_probes")):
                pg.get_by_text(re.compile(rf"^{fid} · ")).first.click(); pg.wait_for_timeout(3000)
                if fid == "C": pg.get_by_text(re.compile(r"^Example 2 · ")).first.click(); pg.wait_for_timeout(3000)
                pg.screenshot(path=str(SHOTS / f"{name}.png"), full_page=True)
            pg.get_by_text("Overall metrics (all flows)").scroll_into_view_if_needed(); pg.wait_for_timeout(800)
            pg.screenshot(path=str(SHOTS / "14_streamlit_tab6_overall_metrics.png"), full_page=True)
            pg.close(); ctx.close(); br.close()
        shots = sorted(p.name for p in SHOTS.glob("*.png")); print("screenshots:", shots)
        assert len(shots) >= 14, "expected 14 screenshots"
    finally:
        for p in procs: kill_tree(p)
        print("servers terminated")


if __name__ == "__main__":
    main()
