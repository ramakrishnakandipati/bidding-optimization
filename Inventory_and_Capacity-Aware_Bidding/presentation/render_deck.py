"""Mini PPTX renderer (no Office/LibreOffice available): draws every slide to PNG for visual QA and builds an image PDF."""
from __future__ import annotations

import io
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pptkit import LINE, fkey, layout, pil_font  # noqa: E402

W_PX, H_PX = 1920, 1080
EMU_PX = W_PX / 12192000.0
PT_PX = 2.0                  # 144 dpi


def col(c):
    return tuple(c) if c is not None else None


def paragraphs_of(tf):
    out = []
    for p in tf.paragraphs:
        pPr = p._p.find(qn("a:pPr"))
        bullet = pPr is not None and pPr.find(qn("a:buChar")) is not None
        runs = []
        for r in p.runs:
            f = r.font
            runs.append({"text": r.text, "size": f.size.pt if f.size else 14, "bold": bool(f.bold), "italic": bool(f.italic),
                         "mono": (f.name or "") == "Consolas", "color": tuple(f.color.rgb) if f.color and f.color.type is not None else (27, 42, 58)})
        sa = p.space_after.pt if p.space_after is not None else 0
        out.append({"runs": runs, "bullet": bullet, "align": p.alignment, "space": sa})
    return out


def draw_text(d, tf, x, y, w, h):
    ml, mt, mr, mb = (tf.margin_left or 0) * EMU_PX, (tf.margin_top or 0) * EMU_PX, (tf.margin_right or 0) * EMU_PX, (tf.margin_bottom or 0) * EMU_PX
    pars = paragraphs_of(tf)
    inner_w_pt = (w - ml - mr) / PT_PX
    ind_pt = 14.4
    blocks = []
    total = 0.0
    for i, p in enumerate(pars):
        if not p["runs"]:
            continue
        lines = layout(p["runs"], inner_w_pt - (ind_pt if p["bullet"] else 0))
        hh = sum(l["h"] for l in lines)
        blocks.append((p, lines, hh)); total += hh + (p["space"] if i < len(pars) - 1 else 0)
    avail = (h - mt - mb) / PT_PX
    anchor = tf.vertical_anchor
    off = 0 if anchor in (None, MSO_ANCHOR.TOP) else (avail - total) / 2 if anchor == MSO_ANCHOR.MIDDLE else avail - total
    cy = y + mt + max(off, 0) * PT_PX
    for p, lines, hh in blocks:
        for ln in lines:
            width_pt = sum(__import__("pptkit").text_w(t.rstrip(), fkey(r["bold"], r["italic"], r["mono"]), r["size"]) for t, r, _ in ln["items"])
            al = p["align"]
            base_x = x + ml + (ind_pt * PT_PX if p["bullet"] else 0)
            avail_w = inner_w_pt - (ind_pt if p["bullet"] else 0)
            sx = base_x + (((avail_w - width_pt) / 2) * PT_PX if al == PP_ALIGN.CENTER else (avail_w - width_pt) * PT_PX if al == PP_ALIGN.RIGHT else 0)
            for t, r, px in ln["items"]:
                f = pil_font(fkey(r["bold"], r["italic"], r["mono"]), r["size"] * PT_PX / 10.0 * 10 / 10, scale=1) if False else None
                from PIL import ImageFont
                font = ImageFont.truetype(str(__import__("pptkit").FONT_FILES[fkey(r["bold"], r["italic"], r["mono"])]), max(1, round(r["size"] * PT_PX)))
                d.text((sx + px * PT_PX, cy + (ln["h"] - r["size"]) * 0.55 * PT_PX), t.rstrip(), font=font, fill=r["color"], anchor="la")
            if p["bullet"] and ln is lines[0]:
                font = ImageFont.truetype(str(__import__("pptkit").FONT_FILES["r"]), round(14 * PT_PX))
                d.text((x + ml, cy), "•", font=font, fill=p["runs"][0]["color"], anchor="la")
            cy += ln["h"] * PT_PX
        cy += p["space"] * PT_PX


def render_slide(slide, prs):
    bg = (255, 255, 255)
    try:
        if slide.background.fill.type == 1:
            bg = tuple(slide.background.fill.fore_color.rgb)
    except Exception:
        pass
    im = Image.new("RGB", (W_PX, H_PX), bg)
    d = ImageDraw.Draw(im)
    for sh in slide.shapes:
        x, y, w, h = [v * EMU_PX for v in (sh.left, sh.top, sh.width, sh.height)] if sh.shape_type != MSO_SHAPE_TYPE.LINE else (0, 0, 0, 0)
        st = sh.shape_type
        if st == MSO_SHAPE_TYPE.PICTURE:
            pic = Image.open(io.BytesIO(sh.image.blob)).convert("RGB").resize((max(1, round(w)), max(1, round(h))), Image.LANCZOS)
            im.paste(pic, (round(x), round(y)))
        elif st == MSO_SHAPE_TYPE.LINE or sh.element.tag.endswith("cxnSp"):
            x1, y1, x2, y2 = [v * EMU_PX for v in (sh.begin_x, sh.begin_y, sh.end_x, sh.end_y)]
            c = tuple(sh.line.color.rgb); lw = max(1, round(sh.line.width.pt * PT_PX))
            d.line([(x1, y1), (x2, y2)], fill=c, width=lw)
            if sh.element.find(".//" + qn("a:tailEnd")) is not None:
                import math
                ang = math.atan2(y2 - y1, x2 - x1); L = 6 * lw + 6
                for s_ in (-1, 1):
                    d.line([(x2, y2), (x2 - L * math.cos(ang - s_ * 0.45), y2 - L * math.sin(ang - s_ * 0.45))], fill=c, width=lw)
        elif getattr(sh, "has_table", False) and sh.has_table:
            tbl = sh.table
            cy = y
            for ri, row in enumerate(tbl.rows):
                rh = row.height * EMU_PX
                cx = x
                for ci, cell in enumerate(row.cells):
                    cw = tbl.columns[ci].width * EMU_PX
                    fill = tuple(cell.fill.fore_color.rgb) if cell.fill.type == 1 else (255, 255, 255)
                    d.rectangle([cx, cy, cx + cw, cy + rh], fill=fill)
                    draw_text(d, cell.text_frame, cx, cy, cw, rh) if False else None
                    # cell text (margins from cell)
                    class _TF:  # adapt cell margins
                        pass
                    tf = cell.text_frame
                    tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = cell.margin_left, cell.margin_right, cell.margin_top, cell.margin_bottom
                    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
                    draw_text(d, tf, cx, cy, cw, rh)
                    cx += cw
                d.line([(x, cy + rh), (x + sum(c.width for c in tbl.columns) * EMU_PX, cy + rh)], fill=(222, 228, 235), width=1)
                cy += rh
        else:
            geom = sh.element.find(".//" + qn("a:prstGeom"))
            prst = geom.get("prst") if geom is not None else "rect"
            fill = tuple(sh.fill.fore_color.rgb) if sh.fill.type == 1 else None
            ln = None
            try:
                if sh.line.fill.type == 1:
                    ln = (tuple(sh.line.color.rgb), max(1, round(sh.line.width.pt * PT_PX)))
            except Exception:
                pass
            if fill or ln:
                kw = {"fill": fill, "outline": ln[0] if ln else None, "width": ln[1] if ln else 0}
                if prst == "roundRect":
                    r = sh.adjustments[0] * min(w, h)
                    d.rounded_rectangle([x, y, x + w, y + h], radius=r, **kw)
                elif prst == "ellipse":
                    d.ellipse([x, y, x + w, y + h], **kw)
                else:
                    d.rectangle([x, y, x + w, y + h], **kw)
            if sh.has_text_frame and sh.text_frame.text.strip():
                draw_text(d, sh.text_frame, x, y, w, h)
    return im


def main(pptx_path: str, out_dir: str, pdf_path: str | None = None, only: list[int] | None = None):
    prs = Presentation(pptx_path)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    pages = []
    for i, s in enumerate(prs.slides, 1):
        if only and i not in only:
            continue
        im = render_slide(s, prs)
        im.save(out / f"s{i:02d}.png")
        pages.append(im.resize((1600, 900), Image.LANCZOS))
    if pdf_path and not only:
        pages[0].save(pdf_path, "PDF", save_all=True, append_images=pages[1:], resolution=120.0, quality=88)
    print("rendered", len(pages), "slides")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None,
         [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else None)
