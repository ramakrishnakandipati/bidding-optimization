"""Render docs/diagrams/*.mmd to PNG (and validate the Mermaid syntax) with a local mermaid + headless Chromium.

Usage: npm install mermaid (in any folder), then
    python scripts/render_diagrams.py --mermaid path/to/node_modules/mermaid/dist/mermaid.min.js
"""
import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--mermaid", required=True)
args = ap.parse_args()
src = Path(args.mermaid).read_text(encoding="utf-8")
bad = 0
with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1800, "height": 1200}, device_scale_factor=2)
    page.set_content("<html><body style='margin:0;background:white'><div id='out'></div></body></html>")
    page.add_script_tag(content=src)
    page.evaluate("mermaid.initialize({startOnLoad:false, theme:'base', securityLevel:'loose', "
                  "themeVariables:{fontFamily:'Arial', primaryColor:'#EEF4F2', primaryBorderColor:'#0F8B6D', lineColor:'#5A6B66', "
                  "primaryTextColor:'#14221E', secondaryColor:'#FFF4E0', tertiaryColor:'#FFFFFF'}, flowchart:{htmlLabels:true, curve:'basis'}})")
    for mmd in sorted((ROOT / "docs" / "diagrams").glob("*.mmd")):
        code = mmd.read_text(encoding="utf-8")
        try:
            svg = page.evaluate("async (c) => { const r = await mermaid.render('g' + Math.floor(Math.random()*1e6), c); return r.svg; }", code)
        except Exception as e:  # syntax error
            print("FAIL", mmd.name, str(e)[:300])
            bad += 1
            continue
        page.evaluate("(s) => { document.getElementById('out').innerHTML = s; }", svg)
        el = page.locator("#out svg")
        el.screenshot(path=str(mmd.with_suffix(".png")))
        print("ok  ", mmd.name)
    browser.close()
sys.exit(1 if bad else 0)
