"""Approximate layout QA without a renderer: text-box overflow and table heights using real font metrics."""
import sys
from pptx import Presentation
from pptx.util import Emu
from PIL import ImageFont
F = "C:/Windows/Fonts/"
FONTS = {("Calibri", False): "calibri.ttf", ("Calibri", True): "calibrib.ttf", ("Cambria", False): "cambria.ttc", ("Cambria", True): "cambriab.ttf"}
cache = {}
def font(name, bold, size):
    k = (name if name in ("Calibri", "Cambria") else "Calibri", bool(bold), round(size * 4))
    if k not in cache:
        cache[k] = ImageFont.truetype(F + FONTS[(k[0], k[1])], int(round(size * 4)))   # 4x for precision
    return cache[k]
def text_w(t, name, bold, size): return font(name, bold, size).getlength(t) / 4.0
def wrap_lines(runs, width_pt):
    # runs: list of (text, name, bold, size); greedy word wrap, returns (#lines, max size)
    words = []
    for t, n, b, s in runs:
        for i, w in enumerate(t.replace("\n", " \n ").split(" ")):
            words.append((w, n, b, s))
    lines, cur, mx = 1, 0.0, 0
    for w, n, b, s in words:
        mx = max(mx, s)
        if w == "\n": lines += 1; cur = 0; continue
        ww = text_w(w + " ", n, b, s)
        if cur + ww > width_pt and cur > 0: lines += 1; cur = ww
        else: cur += ww
    return lines, mx
def frame_height(tf, width_pt, default=18):
    total = 0.0
    for p in tf.paragraphs:
        runs = []
        for r in p.runs:
            f = r.font; size = f.size.pt if f.size else default
            runs.append((r.text, f.name or "Calibri", f.bold, size))
        if not runs: total += default * 1.2; continue
        indent = 14 if p._p.pPr is not None and p._p.pPr.find('{http://schemas.openxmlformats.org/drawingml/2006/main}buChar') is not None else 0
        n, mx = wrap_lines(runs, width_pt - indent)
        total += n * mx * 1.2 + 6 * (1 if indent else 0)
    return total / 72.0
prs = Presentation(sys.argv[1]); issues = 0
for i, s in enumerate(prs.slides, 1):
    boxes = []
    for sh in s.shapes:
        x, y, w, h = [Emu(v).inches for v in (sh.left, sh.top, sh.width, sh.height)]
        if sh.has_text_frame and sh.text_frame.text.strip():
            tf = sh.text_frame
            ml, mr = (tf.margin_left or 0), (tf.margin_right or 0)
            need = frame_height(tf, (w - Emu(ml).inches - Emu(mr).inches) * 72)
            if need > h + 0.05:
                issues += 1; print(f"slide {i}: TEXT overflow need {need:.2f}in > {h:.2f}in :: {tf.text[:50]!r}")
        if sh.has_table:
            tbl = sh.table; tot = 0
            for r in tbl.rows:
                rh = Emu(r.height).inches; need_r = 0
                for ci, c in enumerate(r.cells):
                    cw = Emu(tbl.columns[ci].width).inches - 0.16
                    need_r = max(need_r, frame_height(c.text_frame, cw * 72) + 0.07)
                tot += max(rh, need_r)
            if y + tot > 6.98:
                issues += 1; print(f"slide {i}: TABLE bottom {y + tot:.2f}in (placed {y:.2f}, est height {tot:.2f})")
            boxes.append((x, y, w, tot, "table"))
        else: boxes.append((x, y, w, h, sh.name))
    for a in boxes:
        if a[4] == "table":
            for b in boxes:
                if b is a: continue
                if b[1] >= a[1] + 0.05 and b[1] < a[1] + a[3] - 0.02 and not (b[0] >= a[0] + a[2] or b[0] + b[2] <= a[0]):
                    issues += 1; print(f"slide {i}: table (est bottom {a[1]+a[3]:.2f}) overlaps shape {b[4]!r} at y={b[1]:.2f}")
print("issues:", issues, "slides:", len(prs.slides))
