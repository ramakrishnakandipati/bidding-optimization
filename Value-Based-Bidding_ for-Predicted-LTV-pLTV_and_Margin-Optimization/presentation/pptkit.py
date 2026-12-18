"""Small python-pptx toolkit: explicit text metrics (real Calibri), fit checks, tables, arrows."""
from __future__ import annotations

from pathlib import Path

from lxml import etree
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

FD = Path("C:/Windows/Fonts")
FONT_FILES = {"r": FD / "calibri.ttf", "b": FD / "calibrib.ttf", "i": FD / "calibrii.ttf", "bi": FD / "calibriz.ttf", "m": FD / "consola.ttf", "mb": FD / "consolab.ttf"}
LINE = 1.22  # Calibri single line spacing factor
_cache: dict = {}


def rgb(h: str) -> RGBColor:
    return RGBColor.from_string(h)


def pil_font(key: str, pt: float, scale: int = 10):
    k = (key, round(pt * scale))
    if k not in _cache:
        _cache[k] = ImageFont.truetype(str(FONT_FILES[key]), max(1, round(pt * scale)))
    return _cache[k]


def fkey(bold=False, italic=False, mono=False) -> str:
    if mono:
        return "mb" if bold else "m"
    return "bi" if bold and italic else "b" if bold else "i" if italic else "r"


def text_w(s: str, key: str, pt: float) -> float:
    return pil_font(key, pt).getlength(s) / 10.0   # points


def layout(runs: list[dict], width_pt: float) -> list[dict]:
    """Word-wrap runs [{text,size,bold,italic,mono,color}] into lines -> [{'items':[(text,run,x)], 'h':pt}]"""
    words = []
    for r in runs:
        k = fkey(r.get("bold"), r.get("italic"), r.get("mono"))
        parts = r["text"].split(" ")
        for i, w in enumerate(parts):
            words.append((w + (" " if i < len(parts) - 1 else ""), r, k))
    lines, cur, x = [], [], 0.0
    for w, r, k in words:
        ww = text_w(w, k, r["size"])
        if cur and x + text_w(w.rstrip(), k, r["size"]) > width_pt + 0.01:
            lines.append(cur); cur, x = [], 0.0
        cur.append((w, r, x)); x += ww
    lines.append(cur)
    out = []
    for ln in lines:
        h = max([r["size"] for _, r, _ in ln] or [runs[0]["size"] if runs else 12]) * LINE
        out.append({"items": ln, "h": h})
    return out


WARN: list[str] = []
THEME_FONT = "Calibri"


def norm_paras(paras, size, color, bold, bullet, space):
    """-> list of dict(runs=[...], bullet=bool, align=None, space=pt)"""
    if isinstance(paras, str):
        paras = [paras]
    out = []
    for p in paras:
        opts = {}
        if isinstance(p, tuple):
            p, opts = p
        runs = []
        if isinstance(p, str):
            p = [(p, {})]
        for t, ro in p:
            d = {"text": t, "size": ro.get("size", opts.get("size", size)), "bold": ro.get("bold", opts.get("bold", bold)),
                 "italic": ro.get("italic", opts.get("italic", False)), "mono": ro.get("mono", opts.get("mono", False)),
                 "color": ro.get("color", opts.get("color", color))}
            runs.append(d)
        out.append({"runs": runs, "bullet": opts.get("bullet", bullet), "align": opts.get("align"), "space": opts.get("space", space)})
    return out


def para_height(par, width_pt, indent_pt=0.0) -> float:
    return sum(l["h"] for l in layout(par["runs"], width_pt - (indent_pt if par["bullet"] else 0)))


def strip_style(shape):
    st = shape._element.find(qn("p:style"))
    if st is not None:
        shape._element.remove(st)


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        self.blank = self.prs.slide_layouts[6]
        self.slides: list = []
        self.cur = 0

    # ---------- slide
    def slide(self, bg: str | None = "FFFFFF", notes: str = ""):
        s = self.prs.slides.add_slide(self.blank)
        if bg:
            s.background.fill.solid(); s.background.fill.fore_color.rgb = rgb(bg)
        self.slides.append(s); self.cur = len(self.slides)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    # ---------- text / shapes
    def tb(self, s, x, y, w, h, paras, size=14, color="1B2A3A", bold=False, align="l", anchor="t", fill=None, line=None, lw=0.75,
           shape="text", radius=0.06, margins=(0.07, 0.04, 0.07, 0.04), space=3, bullet=False, check=True, shadow=False, auto=None):
        if auto:
            hi, lo = auto
            sz = hi
            while sz > lo:
                pp = norm_paras(paras, sz, color, bold, bullet, space)
                tot = sum(para_height(p_, (w - margins[0] - margins[2]) * 72, 14.4) + (p_["space"] if i_ < len(pp) - 1 else 0) for i_, p_ in enumerate(pp))
                if tot / 72 + margins[1] + margins[3] <= h:
                    break
                sz -= 0.5
            size = max(sz, lo)
        if shape == "text" and fill is None and line is None:
            sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        else:
            kind = {"rect": MSO_SHAPE.RECTANGLE, "round": MSO_SHAPE.ROUNDED_RECTANGLE, "text": MSO_SHAPE.RECTANGLE, "oval": MSO_SHAPE.OVAL}[shape]
            sh = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h)); strip_style(sh)
            if shape == "round":
                sh.adjustments[0] = min(0.5, radius / min(w, h)) if min(w, h) > 0 else 0.1
            if fill:
                sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
            else:
                sh.fill.background()
            if line:
                sh.line.color.rgb = rgb(line); sh.line.width = Pt(lw)
            else:
                sh.line.fill.background()
        tf = sh.text_frame
        tf.word_wrap = True
        tf.auto_size = None
        ml, mt, mr, mb = margins
        tf.margin_left, tf.margin_top, tf.margin_right, tf.margin_bottom = Inches(ml), Inches(mt), Inches(mr), Inches(mb)
        tf.vertical_anchor = {"t": MSO_ANCHOR.TOP, "m": MSO_ANCHOR.MIDDLE, "b": MSO_ANCHOR.BOTTOM}[anchor]
        pars = norm_paras(paras, size, color, bold, bullet, space)
        indent = 0.2 * 72
        total = 0.0
        for i, par in enumerate(pars):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            al = par["align"] or align
            p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[al]
            p.space_after = Pt(par["space"]) if i < len(pars) - 1 else Pt(0)
            p.space_before = Pt(0)
            p.line_spacing = 1.0
            if par["bullet"]:
                pPr = p._p.get_or_add_pPr()
                pPr.set("marL", str(int(Emu(Inches(0.2))))); pPr.set("indent", str(-int(Emu(Inches(0.2)))))
                bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•")
            for rd in par["runs"]:
                r = p.add_run(); r.text = rd["text"]
                f = r.font; f.size = Pt(rd["size"]); f.bold = bool(rd["bold"]); f.italic = bool(rd["italic"])
                f.name = "Consolas" if rd["mono"] else THEME_FONT
                f.color.rgb = rgb(rd["color"])
            total += para_height(par, (w - ml - mr) * 72, indent) + (par["space"] if i < len(pars) - 1 else 0)
        need = total / 72 + mt + mb
        if check and need > h + 0.03:
            snippet = pars[0]["runs"][0]["text"][:50]
            WARN.append(f"slide {self.cur}: text overflow need {need:.2f}in > box {h:.2f}in :: {snippet!r}")
        sh._need = need
        return sh

    def card(self, s, x, y, w, h, fill="F4F7FA", line=None, radius=0.1):
        return self.tb(s, x, y, w, h, "", fill=fill, line=line, shape="round", radius=radius, check=False)

    def arrow(self, s, x1, y1, x2, y2, color="6B7785", w=1.75, head=True):
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2)); strip_style(c)
        c.line.color.rgb = rgb(color); c.line.width = Pt(w)
        if head:
            ln = c.line._get_or_add_ln(); te = etree.SubElement(ln, qn("a:tailEnd")); te.set("type", "triangle"); te.set("w", "med"); te.set("len", "med")
        return c

    def img(self, s, path, x, y, w=None, h=None):
        """Fit inside (w,h) box keeping aspect; returns (x,y,w,h) actually used (left/top aligned, centred if both given)."""
        iw, ih = Image.open(path).size
        ar = iw / ih
        if w and h:
            bw, bh = (w, w / ar) if w / ar <= h else (h * ar, h)
        elif w:
            bw, bh = w, w / ar
        else:
            bw, bh = h * ar, h
        ox = x + ((w - bw) / 2 if w and h else 0)
        s.shapes.add_picture(str(path), Inches(ox), Inches(y), Inches(bw), Inches(bh))
        return ox, y, bw, bh

    # ---------- table
    def table(self, s, x, y, w, col_w, rows, size=11, header_fill="0B2239", header_color="FFFFFF", zebra="F4F7FA", bold_first_col=False,
              align=None, colors=None, row_fill=None, max_h=None, pad=0.045, fill_h=None):
        """rows[0] is header. col_w relative weights. Returns table height (in)."""
        tot = sum(col_w); cw = [w * c / tot for c in col_w]
        n, m = len(rows), len(col_w)
        align = align or ["l"] + ["r"] * (m - 1)

        def measure(sz, pd_):
            hs = []
            for ri, row in enumerate(rows):
                hh = 0
                for ci, cell in enumerate(row):
                    lines = layout([{"text": str(cell), "size": sz, "bold": ri == 0 or (bold_first_col and ci == 0)}], (cw[ci] - (0.30 if ri == 0 else 0.16)) * 72)
                    hh = max(hh, sum(l["h"] for l in lines) / 72 + 2 * pd_)
                hs.append(hh)
            return hs
        if fill_h:
            sz = 15.0
            while sz > size and sum(measure(sz, pad + 0.02)) > fill_h:
                sz -= 0.5
            size = max(sz, size); pad = pad + 0.02 if sz > size - 0.01 else pad
        heights = measure(size, pad)
        th = sum(heights)
        if (max_h and th > max_h + 0.02) or y + th > 7.0:
            WARN.append(f"slide {self.cur}: table height {th:.2f}in at y={y:.2f} overflows (max_h={max_h})")
        gf = s.shapes.add_table(n, m, Inches(x), Inches(y), Inches(w), Inches(th))
        tbl = gf.table
        tblPr = tbl._tbl.tblPr
        for a in ("firstRow", "bandRow"):
            tblPr.set(a, "0")
        sid = tblPr.find(qn("a:tableStyleId"))
        if sid is not None:
            sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"   # "No Style, No Grid"
        for ci, cwi in enumerate(cw):
            tbl.columns[ci].width = Inches(cwi)
        for ri, row in enumerate(rows):
            tbl.rows[ri].height = Inches(heights[ri])
            for ci, cell in enumerate(row):
                c = tbl.cell(ri, ci)
                c.margin_left = c.margin_right = Inches(0.07); c.margin_top = c.margin_bottom = Inches(pad)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf = c.text_frame; tf.word_wrap = True
                p = tf.paragraphs[0]
                p.alignment = {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[align[ci] if ri else ("l" if align[ci] == "l" else align[ci])]
                r = p.add_run(); r.text = str(cell)
                f = r.font; f.size = Pt(size); f.name = THEME_FONT
                f.bold = ri == 0 or (bold_first_col and ci == 0)
                col = header_color if ri == 0 else (colors.get((ri, ci)) if colors and (ri, ci) in colors else "1B2A3A")
                f.color.rgb = rgb(col)
                fill = header_fill if ri == 0 else ((row_fill or {}).get(ri) or (zebra if ri % 2 == 0 else "FFFFFF"))
                c.fill.solid(); c.fill.fore_color.rgb = rgb(fill)
        return th
