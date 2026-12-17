"""Collect live worked examples (via the Flask API) and crop Streamlit screenshots into story panels for the deck."""
import json, subprocess, sys, time, urllib.request
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "assets"
ASSETS.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT))
from src.utils.device import load_config   # noqa: E402

EX_A = {"publisher_bundle_id": "com.studio0042", "publisher_genre": "4X Strategy", "ad_format": "Playable", "creative_id": "cr_017", "device_tier": "Flagship GPU",
        "os": "iOS", "skan_privacy_flag": 1, "connection_type": "Wi-Fi", "hour_of_day": 20, "country_tier": 1, "floor_price_ecpm": 6.0}
EX_B = {"publisher_bundle_id": "com.studio0310", "publisher_genre": "Hyper-Casual", "ad_format": "Interstitial", "creative_id": "cr_101", "device_tier": "Budget",
        "os": "Android", "skan_privacy_flag": 0, "connection_type": "4G", "hour_of_day": 4, "country_tier": 3, "floor_price_ecpm": 3.0}


def call(base, path, body=None):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


def live_examples():
    cfg = load_config(); base = f"http://127.0.0.1:{cfg['api']['port']}"
    proc = subprocess.Popen([sys.executable, "-m", "src.api.flask_app"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(90):
            try:
                call(base, "/health"); break
            except Exception:
                time.sleep(1)
        sim = call(base, "/v1/simulate_auction", {"n_impressions": 20000, "target_roas": 1.5, "budget_fraction": 0.15, "seed": 0})
        lam = sim["pacing"]["lambda"]
        out = {"sim_budget": sim["budget"], "sim_results": sim["results"]}
        for key, ex in (("A", EX_A), ("B", EX_B)):
            l = lam[int(ex["hour_of_day"] / 24 * len(lam))]
            out[key] = {"impression": ex, "lambda": l, "trace": call(base, "/v1/trace", {"impression": ex, "target_roas": 1.5, "pacing_lambda": l}),
                        "bid": call(base, "/v1/bid", {"impression": ex, "target_roas": 1.5, "pacing_lambda": l})}
        return out
    finally:
        proc.terminate(); proc.wait(timeout=15)


def crop(src, name, y0, y1):
    im = Image.open(ROOT / "output/screenshots" / src)
    im.crop((int(0), int(y0), im.width, min(int(y1), im.height))).save(ASSETS / name)


if __name__ == "__main__":
    (ASSETS / "live_examples.json").write_text(json.dumps(live_examples(), indent=1))
    # tab 0 (1500 x 4803): overall+stage0 | stage1+2 | stage3+4 | stage5+6
    for n, (a, b) in {"s_t0_c1": (120, 1150), "s_t0_c2": (1150, 2360), "s_t0_c3": (2360, 3350), "s_t0_c4": (3350, 4803)}.items():
        crop("tab0_end_to_end_flow.png", n + ".png", a, b)
    for tab, slug in {1: "tab1_bid_inspector", 2: "tab2_cohort_explorer", 3: "tab3_auction_simulator", 4: "tab4_distillation_diagnostics", 5: "tab5_api_latency_monitor"}.items():
        Image.open(ROOT / f"output/screenshots/{slug}.png").save(ASSETS / f"s_t{tab}.png")
    Image.open(ROOT / "output/screenshots/flask_swagger_ui.png").save(ASSETS / "s_swagger.png")
    print("assets ready")
