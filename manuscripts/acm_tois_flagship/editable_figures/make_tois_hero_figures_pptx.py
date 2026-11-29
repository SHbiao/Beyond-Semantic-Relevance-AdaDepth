"""Generate 100% native, fully editable PowerPoint (.pptx) files for Fig. 1 and Fig. 2
matching the ACM TOIS calm Morandi-pastel design in make_tois_hero_figures.py.

Every box, trapezoid, diamond, arrow, vector icon, and formula label is a native
PowerPoint vector shape / editable text box (zero embedded raster images).

Outputs (saved in 0.旗舰版/editable_figures/):
  1. fig01_task_beyond_relevance.pptx   (12.30 x 6.675 in, exact 8.20:4.45 ratio)
  2. fig02_adadepth_method_pipeline.pptx (12.60 x 7.125 in, exact 8.40:4.75 ratio)
  3. fig01_fig02_editable_pack.pptx     (2-slide 16:9 widescreen pack containing both)
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml

OUT_DIR = Path(r"d:\工作文件\学术\Event_Linking\0.旗舰版\editable_figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_MAIN = "Arial"
FONT_MATH = "Cambria Math"

# Calm Morandi / Nordic Pastel Palette (identical to make_tois_hero_figures.py)
def rgb(hex_str: str) -> RGBColor:
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

C_INK      = rgb("#1E293B")
C_MUTED    = rgb("#52637A")
C_BORDER   = rgb("#C4D1DF")
C_ARROW    = rgb("#475569")
C_WHITE    = rgb("#FFFFFF")

C_BLUE_BG  = rgb("#E9F1FA")
C_BLUE_BD  = rgb("#9EBAD8")
C_BLUE_DK  = rgb("#234A78")
C_BLUE_HDR = rgb("#5C80A8")

C_SAGE_BG  = rgb("#E7F4EC")
C_SAGE_BD  = rgb("#9AC8AD")
C_SAGE_DK  = rgb("#1B5130")

C_ROSE_BG  = rgb("#FBEAEA")
C_ROSE_BD  = rgb("#DFA9A9")
C_ROSE_DK  = rgb("#8F2626")

C_PEACH_BG = rgb("#FDF0DF")
C_PEACH_BD = rgb("#E2B480")
C_PEACH_DK = rgb("#8F3D1B")

C_SLATE_BG = rgb("#F3F6FA")
C_TRAP_BG  = rgb("#DDE5EF")
C_GOLD_BG  = rgb("#FEF08A")
C_GOLD_BD  = rgb("#D9A02B")
C_GOLD_DK  = rgb("#713F12")
C_CHECK_GR = rgb("#2F855A")
C_CROSS_RD = rgb("#B84A4A")


class Canvas:
    """Coordinate helper mapping normalized (0..1, 0..1) bottom-left matplotlib coordinates
    into PowerPoint top-left (Inches) coordinates inside a target frame (ox, oy, W, H)."""

    def __init__(self, slide, ox: float, oy: float, w: float, h: float, font_scale: float = 1.48):
        self.slide = slide
        self.ox = ox
        self.oy = oy
        self.w = w
        self.h = h
        self.fs = font_scale

    def x(self, nx: float) -> Inches:
        return Inches(self.ox + nx * self.w)

    def y(self, ny: float) -> Inches:
        # matplotlib y=0 is bottom, y=1 is top -> PPT y=0 is top
        return Inches(self.oy + (1.0 - ny) * self.h)

    def dx(self, nw: float) -> Inches:
        return Inches(nw * self.w)

    def dy(self, nh: float) -> Inches:
        return Inches(nh * self.h)

    def pt(self, mpl_pt: float) -> Pt:
        return Pt(round(mpl_pt * self.fs, 1))

    def _set_dash(self, shape, dash: str | None) -> None:
        if not dash:
            return
        ln = shape._element.spPr.find(qn("a:ln"))
        if ln is None:
            return
        # Remove existing prstDash
        for child in list(ln):
            if child.tag.endswith("prstDash"):
                ln.remove(child)
        ln.append(parse_xml(f'<a:prstDash xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" val="{dash}"/>'))

    def _set_arrow_end(self, connector, end_type: str = "triangle", size: str = "med") -> None:
        ln = connector._element.spPr.find(qn("a:ln"))
        if ln is None:
            ln = parse_xml('<a:ln xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>')
            connector._element.spPr.append(ln)
        ln.append(parse_xml(
            f'<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="{end_type}" w="{size}" len="{size}"/>'
        ))

    def rbox(
        self, nx: float, ny: float, nw: float, nh: float,
        fc: RGBColor | None = C_WHITE, ec: RGBColor | None = C_BORDER,
        lw: float = 1.25, radius: float = 0.08, dash: str | None = None,
    ):
        # (nx, ny) is bottom-left in mpl coords -> top is ny + nh
        shp = self.slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            self.x(nx), self.y(ny + nh), self.dx(nw), self.dy(nh),
        )
        shp.adjustments[0] = radius
        shp.shadow.inherit = False
        if fc is None:
            shp.fill.background()
        else:
            shp.fill.solid()
            shp.fill.fore_color.rgb = fc
        if ec is None:
            shp.line.fill.background()
        else:
            shp.line.color.rgb = ec
            shp.line.width = Pt(lw * 1.15)
            self._set_dash(shp, dash)
        return shp

    def rect(
        self, nx: float, ny: float, nw: float, nh: float,
        fc: RGBColor | None = C_WHITE, ec: RGBColor | None = None, lw: float = 1.0,
    ):
        shp = self.slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            self.x(nx), self.y(ny + nh), self.dx(nw), self.dy(nh),
        )
        shp.shadow.inherit = False
        if fc is None:
            shp.fill.background()
        else:
            shp.fill.solid()
            shp.fill.fore_color.rgb = fc
        if ec is None:
            shp.line.fill.background()
        else:
            shp.line.color.rgb = ec
            shp.line.width = Pt(lw * 1.15)
        return shp

    def oval(
        self, cx: float, cy: float, rx: float,
        fc: RGBColor | None = C_WHITE, ec: RGBColor | None = C_INK, lw: float = 1.3,
        ry: float | None = None,
    ):
        if ry is None:
            ry = rx * (self.w / self.h)
        shp = self.slide.shapes.add_shape(
            MSO_SHAPE.OVAL,
            self.x(cx - rx), self.y(cy + ry), self.dx(2 * rx), self.dy(2 * ry),
        )
        shp.shadow.inherit = False
        if fc is None:
            shp.fill.background()
        else:
            shp.fill.solid()
            shp.fill.fore_color.rgb = fc
        if ec is None:
            shp.line.fill.background()
        else:
            shp.line.color.rgb = ec
            shp.line.width = Pt(lw * 1.15)
        return shp

    def shape(
        self, shape_type, nx: float, ny: float, nw: float, nh: float,
        fc: RGBColor | None = C_WHITE, ec: RGBColor | None = C_BORDER, lw: float = 1.25,
        rotation: float = 0.0,
    ):
        shp = self.slide.shapes.add_shape(
            shape_type,
            self.x(nx), self.y(ny + nh), self.dx(nw), self.dy(nh),
        )
        shp.shadow.inherit = False
        if rotation:
            shp.rotation = rotation
        if fc is None:
            shp.fill.background()
        else:
            shp.fill.solid()
            shp.fill.fore_color.rgb = fc
        if ec is None:
            shp.line.fill.background()
        else:
            shp.line.color.rgb = ec
            shp.line.width = Pt(lw * 1.15)
        return shp

    def line(
        self, x1: float, y1: float, x2: float, y2: float,
        color: RGBColor = C_ARROW, lw: float = 1.5, dash: str | None = None, arrow: bool = False,
    ):
        conn = self.slide.shapes.add_connector(
            MSO_CONNECTOR.STRAIGHT,
            self.x(x1), self.y(y1), self.x(x2), self.y(y2),
        )
        conn.shadow.inherit = False
        conn.line.color.rgb = color
        conn.line.width = Pt(lw * 1.15)
        self._set_dash(conn, dash)
        if arrow:
            self._set_arrow_end(conn, "triangle", "med")
        return conn

    def textbox(
        self, nx: float, ny: float, nw: float, nh: float,
        lines: list[list[dict]],
        align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE,
        line_spacing: float = 1.12, word_wrap: bool = True,
    ):
        """Add an editable rich-text box.
        `lines` is a list of paragraphs; each paragraph is a list of run dicts:
          {"text": str, "size": float (mpl pt), "bold": bool, "italic": bool,
           "color": RGBColor, "font": str, "sub": bool, "sup": bool}
        """
        tb = self.slide.shapes.add_textbox(self.x(nx), self.y(ny + nh), self.dx(nw), self.dy(nh))
        tf = tb.text_frame
        tf.word_wrap = word_wrap
        tf.vertical_anchor = valign
        tf.margin_left = Inches(0.02)
        tf.margin_right = Inches(0.02)
        tf.margin_top = Inches(0.01)
        tf.margin_bottom = Inches(0.01)

        for p_idx, runs in enumerate(lines):
            p = tf.paragraphs[0] if p_idx == 0 else tf.add_paragraph()
            p.alignment = align
            p.line_spacing = line_spacing
            p.space_before = Pt(0)
            p.space_after = Pt(0)
            for rd in runs:
                r = p.add_run()
                r.text = rd["text"]
                r.font.name = rd.get("font", FONT_MAIN)
                r.font.size = self.pt(rd.get("size", 8.5))
                r.font.bold = rd.get("bold", False)
                r.font.italic = rd.get("italic", False)
                r.font.color.rgb = rd.get("color", C_INK)
                if rd.get("sub"):
                    r._r.get_or_add_rPr().set("baseline", "-25000")
                elif rd.get("sup"):
                    r._r.get_or_add_rPr().set("baseline", "30000")
        return tb

    # ---- Native PowerPoint Vector Icons ----
    def badge_check(self, cx: float, cy: float, rx: float = 0.013, fc: RGBColor = C_CHECK_GR):
        ry = rx * (self.w / self.h)
        self.oval(cx, cy, rx, fc=fc, ec=C_WHITE, lw=1.0, ry=ry)
        self.line(cx - rx * 0.42, cy - ry * 0.02, cx - rx * 0.08, cy - ry * 0.36, color=C_WHITE, lw=1.8)
        self.line(cx - rx * 0.08, cy - ry * 0.36, cx + rx * 0.46, cy + ry * 0.36, color=C_WHITE, lw=1.8)

    def badge_cross(self, cx: float, cy: float, rx: float = 0.013, fc: RGBColor = C_CROSS_RD):
        ry = rx * (self.w / self.h)
        self.oval(cx, cy, rx, fc=fc, ec=C_WHITE, lw=1.0, ry=ry)
        dx, dy = rx * 0.36, ry * 0.36
        self.line(cx - dx, cy - dy, cx + dx, cy + dy, color=C_WHITE, lw=1.8)
        self.line(cx - dx, cy + dy, cx + dx, cy - dy, color=C_WHITE, lw=1.8)

    def icon_doc(self, cx: float, cy: float, s: float = 0.026, color: RGBColor = C_BLUE_DK):
        ar = self.w / self.h
        w, h = s, s * 1.25 * ar
        x0, y0 = cx - w / 2, cy - h / 2
        self.shape(MSO_SHAPE.FOLDED_CORNER, x0, y0, w, h, fc=C_WHITE, ec=color, lw=1.25)
        for dy_f, frac in [(0.62, 0.52), (0.44, 0.62), (0.26, 0.44)]:
            self.line(x0 + w * 0.18, y0 + h * dy_f, x0 + w * (0.18 + frac), y0 + h * dy_f, color=color, lw=1.05)

    def icon_calendar(self, cx: float, cy: float, s: float = 0.027, color: RGBColor = C_BLUE_DK):
        ar = self.w / self.h
        w, h = s * 1.05, s * 1.05 * ar
        x0, y0 = cx - w / 2, cy - h / 2
        self.rbox(x0, y0, w, h * 0.88, fc=C_WHITE, ec=color, lw=1.2, radius=0.14)
        self.rect(x0, y0 + h * 0.62, w, h * 0.26, fc=C_BLUE_BD, ec=color, lw=1.0)
        for rx_f in (0.28, 0.72):
            self.line(x0 + w * rx_f, y0 + h * 0.80, x0 + w * rx_f, y0 + h * 1.0, color=color, lw=1.4)
        for gx in (0.26, 0.50, 0.74):
            for gy in (0.22, 0.42):
                self.oval(x0 + w * gx, y0 + h * gy, s * 0.06, fc=color, ec=None)

    def icon_rocket(self, cx: float, cy: float, s: float = 0.022, color: RGBColor = C_SAGE_DK):
        ar = self.w / self.h
        w, h = s * 0.70, s * 1.12 * ar
        self.shape(MSO_SHAPE.PENTAGON, cx - w / 2, cy - h / 2, w, h, fc=C_WHITE, ec=color, lw=1.2, rotation=-45)
        self.oval(cx + s * 0.06, cy + s * 0.06 * ar, s * 0.12, fc=C_BLUE_BD, ec=color, lw=0.9)

    def icon_fence_reject(self, cx: float, cy: float, s: float = 0.052, color: RGBColor = C_ROSE_DK):
        ar = self.w / self.h
        w, h = s, s * 0.62 * ar
        x0, y0 = cx - w / 2, cy - h / 2
        for ry_f in (0.30, 0.68):
            self.line(x0 - w * 0.05, y0 + h * ry_f, x0 + w * 1.05, y0 + h * ry_f, color=color, lw=1.6)
        for rx_f in (0.12, 0.37, 0.63, 0.88):
            px = x0 + w * rx_f
            self.line(px, y0 + h * 0.05, px, y0 + h * 0.92, color=color, lw=2.0)
        self.badge_cross(x0 + w * 0.94, y0 + h * 0.14, rx=0.0115, fc=C_CROSS_RD)

    def icon_magnifier_tree(self, cx: float, cy: float, s: float = 0.054):
        ar = self.w / self.h
        gx, gy = cx - s * 0.28, cy + s * 0.10 * ar
        gr = s * 0.165
        gry = gr * ar
        self.oval(gx, gy, gr, fc=C_WHITE, ec=C_INK, lw=1.4, ry=gry)
        self.line(gx - gr * 0.70, gy - gry * 0.70, gx - gr * 1.45, gy - gry * 1.45, color=C_INK, lw=2.0)
        tx = cx + s * 0.20
        top_y, bot_y = cy + s * 0.23 * ar, cy - s * 0.23 * ar
        lx, rx_n = tx - s * 0.20, tx + s * 0.20
        self.line(tx, top_y, lx, bot_y, color=C_MUTED, lw=1.35)
        self.line(tx, top_y, rx_n, bot_y, color=C_MUTED, lw=1.35)
        self.oval(tx, top_y, s * 0.11, fc=C_BLUE_BG, ec=C_INK, lw=1.2)
        self.oval(lx, bot_y, s * 0.11, fc=C_SAGE_BG, ec=C_INK, lw=1.2)
        self.badge_cross(rx_n, bot_y, rx=s * 0.145, fc=C_CROSS_RD)

    def icon_highlighted_card(self, cx: float, cy: float, s: float = 0.052):
        ar = self.w / self.h
        w, h = s * 1.05, s * 0.72 * ar
        x0, y0 = cx - w / 2, cy - h / 2
        self.rbox(x0, y0, w, h, fc=C_WHITE, ec=C_INK, lw=1.3, radius=0.14)
        self.line(x0 + w * 0.14, y0 + h * 0.74, x0 + w * 0.84, y0 + h * 0.74, color=rgb("#94A3B8"), lw=1.7)
        self.rbox(x0 + w * 0.12, y0 + h * 0.39, w * 0.74, h * 0.20, fc=rgb("#FDE68A"), ec=rgb("#D97706"), lw=0.8, radius=0.25)
        self.line(x0 + w * 0.14, y0 + h * 0.20, x0 + w * 0.56, y0 + h * 0.20, color=rgb("#94A3B8"), lw=1.7)
        self.badge_check(x0 + w * 0.94, y0 + h * 0.12, rx=0.0115, fc=C_CHECK_GR)

    def icon_graph_nodes(self, cx: float, cy: float, s: float = 0.029, color: RGBColor = C_SAGE_DK):
        ar = self.w / self.h
        pts = [(-0.42, 0.32), (0.42, 0.32), (0.0, 0.0), (-0.42, -0.32), (0.42, -0.32)]
        for x, y in pts:
            if (x, y) != (0.0, 0.0):
                self.line(cx, cy, cx + x * s, cy + y * s * ar, color=color, lw=1.25)
        for x, y in pts:
            self.oval(cx + x * s, cy + y * s * ar, s * 0.13, fc=C_WHITE, ec=color, lw=1.2)

    def icon_cylinder(self, cx: float, cy: float, s: float = 0.024, color: RGBColor = C_BLUE_DK):
        ar = self.w / self.h
        w, h = s * 1.15, s * 1.25 * ar
        self.shape(MSO_SHAPE.CAN, cx - w / 2, cy - h / 2, w, h, fc=C_WHITE, ec=color, lw=1.25)

    def icon_speech_bubble(self, cx: float, cy: float, s: float = 0.027, color: RGBColor = C_PEACH_DK):
        ar = self.w / self.h
        w, h = s * 1.25, s * 0.95 * ar
        shp = self.shape(MSO_SHAPE.ROUNDED_RECTANGULAR_CALLOUT, cx - w / 2, cy - h * 0.42, w, h, fc=C_WHITE, ec=color, lw=1.25)
        for dx_f in (-0.22, 0.0, 0.22):
            self.oval(cx + w * dx_f, cy + h * 0.06, s * 0.08, fc=color, ec=None)

    def icon_funnel(self, cx: float, cy: float, s: float = 0.020, color: RGBColor = C_BLUE_DK):
        ar = self.w / self.h
        w, h = s * 1.0, s * 0.92 * ar
        self.shape(MSO_SHAPE.ISOSCELES_TRIANGLE, cx - w / 2, cy - h * 0.05, w, h * 0.55, fc=C_WHITE, ec=color, lw=1.15, rotation=180)
        self.rect(cx - w * 0.14, cy - h * 0.46, w * 0.28, h * 0.44, fc=C_WHITE, ec=color, lw=1.15)

    def icon_shield_check(self, cx: float, cy: float, s: float = 0.023, color: RGBColor = C_INK):
        ar = self.w / self.h
        w, h = s * 0.95, s * 1.12 * ar
        self.shape(MSO_SHAPE.PENTAGON, cx - w / 2, cy - h / 2, w, h, fc=C_WHITE, ec=color, lw=1.25, rotation=90)
        self.line(cx - w * 0.18, cy - h * 0.02, cx - w * 0.02, cy - h * 0.18, color=C_CHECK_GR, lw=1.7)
        self.line(cx - w * 0.02, cy - h * 0.18, cx + w * 0.22, cy + h * 0.15, color=C_CHECK_GR, lw=1.7)


def R(text: str, size: float = 8.5, bold: bool = False, italic: bool = False,
      color: RGBColor = C_INK, font: str = FONT_MAIN, sub: bool = False, sup: bool = False) -> dict:
    return {"text": text, "size": size, "bold": bold, "italic": italic,
            "color": color, "font": font, "sub": sub, "sup": sup}


# ============================================================================
# DRAW FIGURE 1 ON ANY CANVAS
# ============================================================================
def draw_fig01(c: Canvas) -> None:
    # ---- LEFT PANEL: Event Ontology H ----
    c.rbox(0.010, 0.025, 0.280, 0.950, fc=rgb("#FAFCFF"), ec=C_BORDER, lw=1.2, radius=0.05)
    c.textbox(0.015, 0.892, 0.270, 0.072, [[
        R("Event Ontology ", 10.5, bold=True),
        R("H", 10.8, bold=True, italic=True, font=FONT_MATH),
    ]])

    # Storyline
    c.rbox(0.028, 0.720, 0.244, 0.150, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.2, radius=0.12)
    c.icon_doc(0.062, 0.795, s=0.026, color=C_BLUE_DK)
    c.textbox(0.088, 0.795, 0.175, 0.056, [[R("STORYLINE", 9.0, bold=True)]])
    c.textbox(0.084, 0.726, 0.182, 0.074, [
        [R("SL24_STARLINER", 7.4, color=C_MUTED)],
        [R("(Jun 2024–Mar 2025)", 7.3, color=C_MUTED)],
    ], line_spacing=1.08)

    c.line(0.150, 0.720, 0.150, 0.625, color=C_ARROW, lw=1.45, arrow=True)
    c.textbox(0.158, 0.650, 0.115, 0.048, [[
        R("π", 8.5, bold=True, italic=True, color=C_BLUE_DK),
        R("E", 7.5, bold=True, italic=True, color=C_BLUE_DK, sub=True),
        R("(e) = s", 8.2, bold=True, italic=True, color=C_BLUE_DK),
    ]], align=PP_ALIGN.LEFT)

    # Episode
    c.rbox(0.028, 0.458, 0.244, 0.164, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.2, radius=0.12)
    c.icon_calendar(0.062, 0.540, s=0.027, color=C_BLUE_DK)
    c.textbox(0.088, 0.548, 0.175, 0.056, [[
        R("EPISODE ", 9.0, bold=True),
        R("e", 9.2, bold=True, italic=True),
    ]])
    c.textbox(0.084, 0.466, 0.182, 0.082, [
        [R("EP24_08: Uncrewed", 7.5, color=C_MUTED)],
        [R("return & landing", 7.5, color=C_MUTED)],
    ], line_spacing=1.08)

    # Fork arrows pi_A -> a1, a2
    c.line(0.150, 0.458, 0.150, 0.392, color=C_ARROW, lw=1.4)
    c.line(0.085, 0.392, 0.215, 0.392, color=C_ARROW, lw=1.4)
    c.line(0.085, 0.392, 0.085, 0.332, color=C_ARROW, lw=1.4, arrow=True)
    c.line(0.215, 0.392, 0.215, 0.332, color=C_ARROW, lw=1.4, arrow=True)
    c.textbox(0.158, 0.402, 0.125, 0.048, [[
        R("π", 8.3, bold=True, italic=True, color=C_SAGE_DK),
        R("A", 7.3, bold=True, italic=True, color=C_SAGE_DK, sub=True),
        R("(a", 8.0, bold=True, italic=True, color=C_SAGE_DK),
        R("k", 7.0, bold=True, italic=True, color=C_SAGE_DK, sub=True),
        R(") = e", 8.0, bold=True, italic=True, color=C_SAGE_DK),
    ]], align=PP_ALIGN.LEFT)

    # Atomic a1 & a2
    for ax0, cx_a, idx, d_line1, d_line2 in [
        (0.024, 0.085, "1", "Aug 24", "Crew-9 ruling"),
        (0.154, 0.215, "2", "Sep 7", "empty landing"),
    ]:
        c.rbox(ax0, 0.105, 0.122, 0.224, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=1.2, radius=0.10)
        c.icon_rocket(cx_a, 0.285, s=0.022, color=C_SAGE_DK)
        c.textbox(ax0 + 0.002, 0.205, 0.118, 0.048, [[
            R("ATOMIC ", 8.0, bold=True),
            R("a", 8.2, bold=True, italic=True),
            R(idx, 7.2, bold=True, sub=True),
        ]])
        c.rbox(ax0 + 0.008, 0.118, 0.106, 0.082, fc=C_WHITE, ec=C_SAGE_BD, lw=0.85, radius=0.14)
        c.textbox(ax0 + 0.006, 0.118, 0.110, 0.082, [
            [R("Δ", 7.2, bold=True, color=C_SAGE_DK), R(idx, 6.4, bold=True, color=C_SAGE_DK, sub=True), R(": " + d_line1, 7.2, color=C_SAGE_DK)],
            [R(d_line2, 7.2, color=C_SAGE_DK)],
        ], line_spacing=1.08)

    c.textbox(0.018, 0.036, 0.264, 0.048, [[R("Frozen 3-Level Registry", 7.8, italic=True, color=C_MUTED)]])

    # ---- RIGHT PANEL: 3 SUBSTANTIVE PASTEL CASE STRIPS + PRINCIPLE BAR ----
    sx, sw = 0.305, 0.685

    # Case 1: Out-of-Scope (Soft Rose)
    y1, h1 = 0.745, 0.230
    c.rbox(sx, y1, sw, h1, fc=rgb("#FDF4F4"), ec=C_ROSE_BD, lw=1.15, radius=0.09)
    c.textbox(sx + 0.016, y1 + 0.158, 0.45, 0.052, [[R("Case 1 · OUT-OF-SCOPE", 8.8, bold=True, color=C_ROSE_DK)]], align=PP_ALIGN.LEFT)
    c.icon_fence_reject(sx + 0.062, y1 + 0.082, s=0.050, color=C_ROSE_DK)
    c.textbox(sx + 0.120, y1 + 0.072, 0.372, 0.092, [
        [R('"Boeing faces new safety alert over', 8.3, italic=True)],
        [R('earlier generation of 737s"', 8.3, italic=True)],
    ], align=PP_ALIGN.LEFT, line_spacing=1.12)
    c.textbox(sx + 0.120, y1 + 0.018, 0.380, 0.046, [[
        R("Hard Neg. (HNS_0043): entity overlap, unregistered", 7.3, color=C_MUTED)
    ]], align=PP_ALIGN.LEFT)
    c.line(sx + 0.494, y1 + 0.110, sx + 0.528, y1 + 0.110, color=C_ARROW, lw=1.55, arrow=True)
    c.rbox(sx + 0.534, y1 + 0.042, 0.136, 0.136, fc=C_ROSE_BG, ec=C_ROSE_BD, lw=1.15, radius=0.14)
    c.textbox(sx + 0.534, y1 + 0.042, 0.136, 0.136, [
        [R("REJECT", 8.8, bold=True, color=C_ROSE_DK)],
        [R("NONE", 8.8, bold=True, color=C_ROSE_DK)],
    ], line_spacing=1.14)

    # Case 2: Over-Descent Trap (Soft Peach)
    y2, h2 = 0.432, 0.292
    c.rbox(sx, y2, sw, h2, fc=rgb("#FEF7EE"), ec=C_PEACH_BD, lw=1.30, radius=0.08)
    c.textbox(sx + 0.016, y2 + 0.224, 0.50, 0.052, [[R("Case 2 · OVER-DESCENT TRAP (66.4% of Errors)", 8.8, bold=True, color=C_PEACH_DK)]], align=PP_ALIGN.LEFT)
    c.icon_magnifier_tree(sx + 0.062, y2 + 0.122, s=0.052)
    c.textbox(sx + 0.118, y2 + 0.136, 0.390, 0.088, [
        [R('"NASA\'s Starliner decision was the right one,', 8.1, italic=True)],
        [R('but it\'s a crushing blow for Boeing"  ', 8.1, italic=True), R("(HNS_0030)", 7.6, color=C_MUTED)],
    ], align=PP_ALIGN.LEFT, line_spacing=1.12)

    # Side-by-side real-score chips
    c.rbox(sx + 0.118, y2 + 0.024, 0.180, 0.094, fc=C_ROSE_BG, ec=C_ROSE_BD, lw=0.95, radius=0.14)
    c.textbox(sx + 0.118, y2 + 0.024, 0.180, 0.094, [
        [R("BGE: 0.595 > 0.572", 6.9, bold=True, color=C_ROSE_DK)],
        [R("Over-descends (", 6.9, bold=True, color=C_ROSE_DK), R("a", 7.0, bold=True, italic=True, color=C_ROSE_DK), R("1", 6.2, bold=True, color=C_ROSE_DK, sub=True), R(")", 6.9, bold=True, color=C_ROSE_DK)],
    ], line_spacing=1.12)

    c.rbox(sx + 0.306, y2 + 0.024, 0.180, 0.094, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=0.95, radius=0.14)
    c.textbox(sx + 0.306, y2 + 0.024, 0.180, 0.094, [
        [R("AdaDepth: ", 6.9, bold=True, color=C_SAGE_DK), R("S", 7.0, bold=True, italic=True, color=C_SAGE_DK), R(" = −0.13", 6.9, bold=True, color=C_SAGE_DK)],
        [R("No Δ", 6.9, bold=True, color=C_SAGE_DK), R("1", 6.2, bold=True, color=C_SAGE_DK, sub=True), R(" ⇒ Stops", 6.9, bold=True, color=C_SAGE_DK)],
    ], line_spacing=1.12)

    c.line(sx + 0.494, y2 + 0.135, sx + 0.528, y2 + 0.135, color=C_ARROW, lw=1.55, arrow=True)
    c.rbox(sx + 0.534, y2 + 0.066, 0.136, 0.142, fc=C_PEACH_BG, ec=C_PEACH_BD, lw=1.15, radius=0.14)
    c.textbox(sx + 0.534, y2 + 0.066, 0.136, 0.142, [
        [R("BACKOFF", 8.6, bold=True, color=C_PEACH_DK)],
        [R("EPISODE ", 8.4, bold=True, color=C_PEACH_DK), R("e", 8.6, bold=True, italic=True, color=C_PEACH_DK)],
    ], line_spacing=1.14)

    # Case 3: Verified Atomic Descent (Soft Sage)
    y3, h3 = 0.152, 0.258
    c.rbox(sx, y3, sw, h3, fc=rgb("#F2F9F4"), ec=C_SAGE_BD, lw=1.15, radius=0.09)
    c.textbox(sx + 0.016, y3 + 0.194, 0.52, 0.050, [[
        R("Case 3 · VERIFIED DESCENT (Verbatim Span ", 8.6, bold=True, color=C_SAGE_DK),
        R("S", 8.6, bold=True, italic=True, color=C_SAGE_DK),
        R("inc", 7.3, bold=True, color=C_SAGE_DK, sub=True),
        R(")", 8.6, bold=True, color=C_SAGE_DK),
    ]], align=PP_ALIGN.LEFT)
    c.icon_highlighted_card(sx + 0.062, y3 + 0.106, s=0.050)
    c.textbox(sx + 0.118, y3 + 0.152, 0.30, 0.044, [[R('"Boeing Starliner,', 8.2, italic=True)]], align=PP_ALIGN.LEFT)

    # Gold highlight box
    c.rbox(sx + 0.118, y3 + 0.072, 0.280, 0.082, fc=C_GOLD_BG, ec=C_GOLD_BD, lw=0.9, radius=0.14)
    c.textbox(sx + 0.124, y3 + 0.072, 0.270, 0.082, [
        [R("leaving its crew behind,", 7.9, bold=True, italic=True, color=C_GOLD_DK)],
        [R('lands in New Mexico"', 7.9, bold=True, italic=True, color=C_GOLD_DK)],
    ], align=PP_ALIGN.LEFT, line_spacing=1.10)

    c.textbox(sx + 0.118, y3 + 0.014, 0.376, 0.046, [[
        R("HNS_0174: ", 7.1, color=C_SAGE_DK),
        R("S", 7.2, italic=True, color=C_SAGE_DK), R("inc", 6.3, color=C_SAGE_DK, sub=True),
        R(" asserts Δ", 7.1, color=C_SAGE_DK), R("2", 6.3, color=C_SAGE_DK, sub=True),
        R("  |  AdaDepth: ", 7.1, color=C_SAGE_DK),
        R("S", 7.2, italic=True, color=C_SAGE_DK), R(" = +1.65 ≥ ", 7.1, color=C_SAGE_DK),
        R("τ̂", 7.4, color=C_SAGE_DK, font=FONT_MATH),
    ]], align=PP_ALIGN.LEFT)

    c.line(sx + 0.494, y3 + 0.122, sx + 0.528, y3 + 0.122, color=C_ARROW, lw=1.55, arrow=True)
    c.rbox(sx + 0.534, y3 + 0.052, 0.136, 0.142, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=1.15, radius=0.14)
    c.textbox(sx + 0.534, y3 + 0.052, 0.136, 0.142, [
        [R("KEEP", 8.6, bold=True, color=C_SAGE_DK)],
        [R("ATOMIC ", 8.3, bold=True, color=C_SAGE_DK), R("a", 8.5, bold=True, italic=True, color=C_SAGE_DK), R("2", 7.3, bold=True, color=C_SAGE_DK, sub=True)],
    ], line_spacing=1.14)

    # Bottom Principle Banner
    c.rbox(sx, 0.025, sw, 0.102, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.15, radius=0.18)
    c.textbox(sx + 0.010, 0.028, sw - 0.020, 0.096, [[
        R("Principle: Atomic descent requires verbatim ", 8.4, bold=True),
        R("S", 8.5, bold=True, italic=True), R("inc", 7.3, bold=True, sub=True),
        R(" asserting Δ(", 8.4, bold=True),
        R("e", 8.5, bold=True, italic=True), R(",", 8.4, bold=True), R("a", 8.5, bold=True, italic=True),
        R(").", 8.4, bold=True),
    ]])


# ============================================================================
# DRAW FIGURE 2 ON ANY CANVAS
# ============================================================================
def draw_fig02(c: Canvas) -> None:
    lx_c = 0.140
    c.textbox(0.005, 0.928, 0.270, 0.056, [[R("Upstream Funnel (Stages 1–2)", 9.4, bold=True)]])

    # Post p card
    c.rbox(0.024, 0.790, 0.232, 0.126, fc=C_SLATE_BG, ec=C_BLUE_BD, lw=1.2, radius=0.14)
    c.icon_doc(0.060, 0.853, s=0.025, color=C_INK)
    c.textbox(0.084, 0.850, 0.168, 0.050, [[R("Incoming Post ", 9.0, bold=True), R("p", 9.2, bold=True, italic=True)]])
    c.textbox(0.084, 0.800, 0.168, 0.044, [[R("text, timestamp, media", 7.2, color=C_MUTED)]])
    c.line(lx_c, 0.790, lx_c, 0.718, color=C_ARROW, lw=1.45, arrow=True)

    # Trapezoid 1: Stage 1 Scope Gate (inverted trapezoid: wider at top!)
    t1 = c.shape(MSO_SHAPE.TRAPEZOID, 0.018, 0.562, 0.244, 0.152, fc=C_TRAP_BG, ec=C_BLUE_BD, lw=1.2, rotation=180)
    t1.adjustments[0] = 0.12
    c.icon_funnel(0.062, 0.656, s=0.020, color=C_BLUE_DK)
    c.textbox(0.078, 0.638, 0.168, 0.050, [[R("Stage 1: Scope", 8.6, bold=True)]])
    c.textbox(0.036, 0.578, 0.208, 0.046, [[R("Storyline / Episode only", 7.1, color=C_MUTED)]])

    # Clean L-elbow NONE exit (cleanly separated from Stage 2 trapezoid)
    c.line(0.031, 0.638, 0.016, 0.638, color=C_ROSE_DK, lw=1.25)
    c.line(0.016, 0.638, 0.016, 0.548, color=C_ROSE_DK, lw=1.25, arrow=True)
    c.rbox(0.002, 0.496, 0.062, 0.048, fc=C_ROSE_BG, ec=C_ROSE_BD, lw=1.05, radius=0.22)
    c.textbox(0.002, 0.496, 0.062, 0.048, [[R("NONE", 7.3, bold=True, color=C_ROSE_DK)]])

    c.line(lx_c, 0.562, lx_c, 0.484, color=C_ARROW, lw=1.45, arrow=True)

    # Trapezoid 2: Stage 2 Decode
    t2 = c.shape(MSO_SHAPE.TRAPEZOID, 0.036, 0.330, 0.208, 0.148, fc=C_TRAP_BG, ec=C_BLUE_BD, lw=1.2, rotation=180)
    t2.adjustments[0] = 0.12
    c.textbox(0.044, 0.402, 0.192, 0.052, [[R("Stage 2: Decode", 8.6, bold=True)]])
    c.textbox(0.044, 0.348, 0.192, 0.046, [[R("GA-HEL-G / Top-1 Gen.", 7.1, color=C_MUTED)]])

    # Side exit Coarse
    c.line(0.048, 0.404, 0.030, 0.404, color=C_SAGE_DK, lw=1.2)
    c.line(0.030, 0.404, 0.030, 0.296, color=C_SAGE_DK, lw=1.2, arrow=True)
    c.rbox(0.002, 0.226, 0.084, 0.068, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=1.05, radius=0.18)
    c.textbox(0.002, 0.226, 0.084, 0.068, [
        [R("Coarse", 7.0, bold=True, color=C_SAGE_DK)],
        [R("(SL / Ep)", 7.0, bold=True, color=C_SAGE_DK)],
    ], line_spacing=1.08)

    c.line(lx_c, 0.330, lx_c, 0.264, color=C_ARROW, lw=1.45, arrow=True)

    # Mini 3-node candidate tree
    e_y, a_y = 0.222, 0.106
    a1_x, a2_x = 0.086, 0.194
    c.line(lx_c, e_y, a1_x, a_y, color=C_INK, lw=1.45)
    c.line(lx_c, e_y, a2_x, a_y, color=rgb("#94A3B8"), lw=1.35)
    c.oval(lx_c, e_y, 0.024, fc=C_WHITE, ec=C_INK, lw=1.4)
    c.textbox(lx_c - 0.024, e_y - 0.032, 0.048, 0.064, [[R("e", 9.6, bold=True, italic=True)]])
    c.oval(a1_x, a_y, 0.024, fc=C_SAGE_BG, ec=C_SAGE_DK, lw=1.4)
    c.textbox(a1_x - 0.024, a_y - 0.032, 0.048, 0.064, [[R("a", 9.0, bold=True, italic=True, color=C_SAGE_DK), R("1", 7.6, bold=True, color=C_SAGE_DK, sub=True)]])
    c.oval(a2_x, a_y, 0.024, fc=C_WHITE, ec=rgb("#94A3B8"), lw=1.3)
    c.textbox(a2_x - 0.024, a_y - 0.032, 0.048, 0.064, [[R("a", 9.0, italic=True, color=C_MUTED), R("2", 7.6, color=C_MUTED, sub=True)]])

    c.textbox(0.005, 0.010, 0.275, 0.046, [[
        R("Leaf Candidates ", 7.3, italic=True, color=C_MUTED),
        R("C", 7.5, italic=True, color=C_MUTED), R("leaf", 6.4, color=C_MUTED, sub=True),
        R(" = {(p,e,a)}", 7.3, italic=True, color=C_MUTED),
    ]])

    # ---- RIGHT CONTAINER: STAGE 3 ADADEPTH ----
    rx0, ry0, rw, rh = 0.296, 0.022, 0.692, 0.920
    c.rbox(rx0, ry0, rw, rh, fc=C_WHITE, ec=rgb("#B6C6D8"), lw=1.35, radius=0.04, dash="dash")
    c.rbox(rx0 + 0.065, 0.910, 0.562, 0.068, fc=C_BLUE_HDR, ec=None, radius=0.22)
    c.textbox(rx0 + 0.065, 0.910, 0.562, 0.068, [[
        R("Stage 3: AdaDepth (Zero Params · Zero Target Labels)", 9.1, bold=True, color=C_WHITE)
    ]])

    # Orthogonal bridge to Stage 3 AdaDepth (drawn AFTER Stage 3 box so arrowhead is crisp & visible!)
    bx = 0.274
    c.line(0.226, 0.106, bx, 0.106, color=C_ARROW, lw=1.45)
    c.line(bx, 0.106, bx, 0.775, color=C_ARROW, lw=1.45)
    c.line(bx, 0.775, 0.312, 0.775, color=C_ARROW, lw=1.45, arrow=True)

    # Three Parallel Pastel Cards (Path A, Path B, Path C)
    pw, ph, py = 0.208, 0.262, 0.625
    px_list = [rx0 + 0.018, rx0 + 0.242, rx0 + 0.466]

    # Path A: Gap Gate
    c.rbox(px_list[0], py, pw, ph, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=1.25, radius=0.10)
    c.textbox(px_list[0] + 0.004, py + 0.205, pw - 0.008, 0.048, [[R("Path A · Gap Gate", 8.6, bold=True)]])
    c.icon_graph_nodes(px_list[0] + pw / 2, py + 0.158, s=0.029, color=C_SAGE_DK)
    c.textbox(px_list[0] + 0.004, py + 0.052, pw - 0.008, 0.072, [
        [R("w", 7.6, italic=True, color=C_SAGE_DK), R("gap", 6.5, color=C_SAGE_DK, sub=True), R(" = 0.5·𝟙[|A", 7.4, color=C_SAGE_DK), R("e", 6.5, italic=True, color=C_SAGE_DK, sub=True), R("|≥2]", 7.4, color=C_SAGE_DK)],
        [R("+ 0.5·", 7.4, color=C_SAGE_DK), R("d", 7.6, italic=True, color=C_SAGE_DK), R("lex", 6.5, color=C_SAGE_DK, sub=True), R("(e, a)", 7.4, italic=True, color=C_SAGE_DK)],
    ], line_spacing=1.10)
    c.textbox(px_list[0] + 0.004, py + 0.008, pw - 0.008, 0.040, [[R("Offline ontology (0 text)", 6.9, color=C_MUTED)]])

    # Path B: 3-Null Rep
    c.rbox(px_list[1], py, pw, ph, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.25, radius=0.10)
    c.textbox(px_list[1] + 0.004, py + 0.205, pw - 0.008, 0.048, [[R("Path B · 3-Null Rep.", 8.6, bold=True)]])
    c.icon_cylinder(px_list[1] + pw / 2, py + 0.160, s=0.023, color=C_BLUE_DK)
    c.textbox(px_list[1] + 0.004, py + 0.074, pw - 0.008, 0.046, [[
        R("L", 7.9, italic=True, color=C_BLUE_DK), R("cal", 6.7, color=C_BLUE_DK, sub=True),
        R(" = ", 7.8, color=C_BLUE_DK), R("m", 7.9, italic=True, color=C_BLUE_DK),
        R(" − E", 7.8, color=C_BLUE_DK), R("U₀", 6.5, color=C_BLUE_DK, sub=True),
        R("[", 7.8, color=C_BLUE_DK), R("m", 7.9, italic=True, color=C_BLUE_DK), R("]", 7.8, color=C_BLUE_DK),
    ]])
    c.rbox(px_list[1] + 0.010, py + 0.014, pw - 0.020, 0.056, fc=C_WHITE, ec=C_BLUE_BD, lw=0.95, radius=0.18)
    c.textbox(px_list[1] + 0.008, py + 0.014, pw - 0.016, 0.056, [[
        R("Anchor ", 6.9, bold=True, color=C_BLUE_DK),
        R("π̂", 7.4, bold=True, color=C_BLUE_DK, font=FONT_MATH),
        R("L", 6.1, bold=True, italic=True, color=C_BLUE_DK, sub=True),
        R(" = mean(", 6.9, bold=True, color=C_BLUE_DK), R("L", 7.0, bold=True, italic=True, color=C_BLUE_DK),
        R("cal", 6.0, bold=True, color=C_BLUE_DK, sub=True), R("≥0)", 6.9, bold=True, color=C_BLUE_DK),
    ]])

    # Path C: Prompt Log-Odds
    c.rbox(px_list[2], py, pw, ph, fc=C_PEACH_BG, ec=C_PEACH_BD, lw=1.25, radius=0.10)
    c.textbox(px_list[2] + 0.004, py + 0.205, pw - 0.008, 0.048, [[R("Path C · Log-Odds", 8.6, bold=True)]])
    c.icon_speech_bubble(px_list[2] + pw / 2, py + 0.160, s=0.026, color=C_PEACH_DK)
    c.textbox(px_list[2] + 0.004, py + 0.052, pw - 0.008, 0.072, [
        [R("SymDiff (", 7.3, color=C_PEACH_DK), R("s", 7.4, italic=True, color=C_PEACH_DK), R("C", 6.3, italic=True, color=C_PEACH_DK, sub=True), R(" − ", 7.3, color=C_PEACH_DK), R("s", 7.4, italic=True, color=C_PEACH_DK), R("P", 6.3, italic=True, color=C_PEACH_DK, sub=True), R(")", 7.3, color=C_PEACH_DK)],
        [R("& Direct", 7.3, color=C_PEACH_DK), R("AB", 6.3, color=C_PEACH_DK, sub=True), R(" (log P", 7.3, color=C_PEACH_DK), R("B", 6.3, color=C_PEACH_DK, sub=True), R("/P", 7.3, color=C_PEACH_DK), R("A", 6.3, color=C_PEACH_DK, sub=True), R(")", 7.3, color=C_PEACH_DK)],
    ], line_spacing=1.10)
    c.textbox(px_list[2] + 0.004, py + 0.008, pw - 0.008, 0.040, [[R("Δ-span faithful (1-pass)", 6.9, color=C_MUTED)]])

    # Converging orthogonal connectors into Fusion Box
    cx_mid = rx0 + rw / 2
    bus_y = 0.588
    for px in px_list:
        c.line(px + pw / 2, py, px + pw / 2, bus_y, color=C_ARROW, lw=1.35)
    c.line(px_list[0] + pw / 2, bus_y, px_list[2] + pw / 2, bus_y, color=C_ARROW, lw=1.35)
    c.line(cx_mid, bus_y, cx_mid, 0.543, color=C_ARROW, lw=1.45, arrow=True)

    # Gap-Weighted Fusion Box
    fw, fh, fy = 0.656, 0.126, 0.415
    c.rbox(rx0 + 0.018, fy, fw, fh, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.25, radius=0.14)
    c.textbox(rx0 + 0.024, fy + 0.066, fw - 0.012, 0.048, [[R("Gap-Weighted Fusion (Robust MAD Standardization)", 9.1, bold=True)]])
    c.textbox(rx0 + 0.024, fy + 0.012, fw - 0.012, 0.052, [[
        R("S", 8.8, italic=True, color=C_BLUE_DK), R("AdaDepth", 7.2, color=C_BLUE_DK, sub=True),
        R(" = (1 − ", 8.6, color=C_BLUE_DK), R("w", 8.8, italic=True, color=C_BLUE_DK), R("gap", 7.2, color=C_BLUE_DK, sub=True),
        R(") ", 8.6, color=C_BLUE_DK), R("z", 8.8, italic=True, color=C_BLUE_DK), R("(", 8.6, color=C_BLUE_DK),
        R("L", 8.8, italic=True, color=C_BLUE_DK), R("cal", 7.2, color=C_BLUE_DK, sub=True),
        R(") + ", 8.6, color=C_BLUE_DK), R("w", 8.8, italic=True, color=C_BLUE_DK), R("gap", 7.2, color=C_BLUE_DK, sub=True),
        R(" · 0.5 (", 8.6, color=C_BLUE_DK), R("z", 8.8, italic=True, color=C_BLUE_DK), R("Sym", 7.2, color=C_BLUE_DK, sub=True),
        R(" + ", 8.6, color=C_BLUE_DK), R("z", 8.8, italic=True, color=C_BLUE_DK), R("Dir", 7.2, color=C_BLUE_DK, sub=True),
        R(")", 8.6, color=C_BLUE_DK),
    ]])

    # Arrow down to Decision Diamond
    c.line(cx_mid, fy, cx_mid, 0.368, color=C_ARROW, lw=1.45, arrow=True)

    # Decision Diamond
    dy_c = 0.310
    dw, dh = 0.095, 0.056
    c.shape(MSO_SHAPE.DIAMOND, cx_mid - dw, dy_c - dh, 2 * dw, 2 * dh, fc=C_SLATE_BG, ec=rgb("#64748B"), lw=1.35)
    c.textbox(cx_mid - dw * 0.85, dy_c - dh * 0.55, dw * 1.70, dh * 1.10, [[
        R("S", 8.8, bold=True, italic=True), R("Ada", 7.2, bold=True, sub=True),
        R(" ≥ ", 8.8, bold=True), R("τ̂", 9.3, bold=True, font=FONT_MATH), R("Ada", 7.2, bold=True, sub=True),
    ]])

    # Dashed Null-Anchor chip beneath diamond + upward dashed arrow
    c.rbox(cx_mid - 0.112, 0.148, 0.224, 0.074, fc=rgb("#F0F6FC"), ec=C_BLUE_BD, lw=1.0, radius=0.16, dash="dash")
    c.textbox(cx_mid - 0.110, 0.148, 0.220, 0.074, [
        [R("Path B Null Anchor ", 7.2, bold=True, color=C_BLUE_DK), R("π̂", 7.7, bold=True, color=C_BLUE_DK, font=FONT_MATH), R("L", 6.3, bold=True, italic=True, color=C_BLUE_DK, sub=True)],
        [R("τ̂", 7.7, bold=True, color=C_BLUE_DK, font=FONT_MATH), R("Ada", 6.3, bold=True, color=C_BLUE_DK, sub=True),
         R(" = Q", 7.2, bold=True, color=C_BLUE_DK), R("1−π̂L", 6.2, bold=True, color=C_BLUE_DK, font=FONT_MATH, sub=True),
         R("(", 7.2, bold=True, color=C_BLUE_DK), R("S", 7.3, bold=True, italic=True, color=C_BLUE_DK), R("Ada", 6.3, bold=True, color=C_BLUE_DK, sub=True), R(")", 7.2, bold=True, color=C_BLUE_DK)],
    ], line_spacing=1.10)
    c.line(cx_mid, 0.222, cx_mid, dy_c - dh - 0.002, color=C_BLUE_DK, lw=1.25, dash="dash", arrow=True)

    # Orthogonal branches to KEEP & BACKOFF
    keep_x, bo_x = rx0 + 0.122, rx0 + rw - 0.122
    c.line(cx_mid - dw, dy_c, keep_x, dy_c, color=C_ARROW, lw=1.35)
    c.line(keep_x, dy_c, keep_x, 0.242, color=C_ARROW, lw=1.4, arrow=True)
    c.line(cx_mid + dw, dy_c, bo_x, dy_c, color=C_ARROW, lw=1.35)
    c.line(bo_x, dy_c, bo_x, 0.242, color=C_ARROW, lw=1.4, arrow=True)
    c.textbox(keep_x, dy_c + 0.005, (cx_mid - dw) - keep_x, 0.036, [[R("Yes", 8.2, bold=True, color=C_BLUE_DK)]])
    c.textbox(cx_mid + dw, dy_c + 0.005, bo_x - (cx_mid + dw), 0.036, [[R("No", 8.2, bold=True, color=C_PEACH_DK)]])

    # KEEP pill & BACKOFF pill
    btn_w, btn_h, btn_y = 0.208, 0.094, 0.146
    c.rbox(keep_x - btn_w / 2, btn_y, btn_w, btn_h, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.25, radius=0.16)
    c.badge_check(keep_x - 0.072, btn_y + 0.062, rx=0.012, fc=rgb("#3B82B6"))
    c.textbox(keep_x - 0.050, btn_y + 0.044, 0.140, 0.042, [[R("KEEP", 9.0, bold=True, color=C_BLUE_DK)]])
    c.textbox(keep_x - btn_w / 2 + 0.004, btn_y + 0.006, btn_w - 0.008, 0.038, [[
        R("atomic_exact (", 7.3), R("s, e, a", 7.4, italic=True), R(")", 7.3)
    ]])

    c.rbox(bo_x - btn_w / 2, btn_y, btn_w, btn_h, fc=C_PEACH_BG, ec=C_PEACH_BD, lw=1.25, radius=0.16)
    c.badge_cross(bo_x - 0.076, btn_y + 0.062, rx=0.012, fc=rgb("#B56537"))
    c.textbox(bo_x - 0.054, btn_y + 0.044, 0.148, 0.042, [[R("BACKOFF", 8.8, bold=True, color=C_PEACH_DK)]])
    c.textbox(bo_x - btn_w / 2 + 0.004, btn_y + 0.006, btn_w - 0.008, 0.038, [[
        R("episode_only (", 7.3), R("s, e, ", 7.4, italic=True), R("∅)", 7.4)
    ]])

    # Arrows down to Legal-Path Validator
    c.line(keep_x, btn_y, keep_x, 0.112, color=C_ARROW, lw=1.4, arrow=True)
    c.line(bo_x, btn_y, bo_x, 0.112, color=C_ARROW, lw=1.4, arrow=True)

    # Bottom wide Legal-Path Validator card
    c.rbox(rx0 + 0.018, 0.040, fw, 0.070, fc=C_SLATE_BG, ec=C_BLUE_BD, lw=1.2, radius=0.22)
    c.icon_shield_check(cx_mid - 0.258, 0.075, s=0.023, color=C_INK)
    c.textbox(rx0 + 0.085, 0.042, fw - 0.080, 0.066, [[
        R("Legal-Path Validator ", 8.5, bold=True),
        R("V", 8.7, bold=True, italic=True), R("H", 7.3, bold=True, italic=True, sub=True),
        R("  (Checks π", 8.5, bold=True), R("E", 7.2, bold=True, italic=True, sub=True),
        R(", π", 8.5, bold=True), R("A", 7.2, bold=True, italic=True, sub=True),
        R(" · 0 Violations)", 8.5, bold=True),
    ]])


def build_single(out_path: Path, slide_w: float, slide_h: float, draw_fn) -> None:
    prs = Presentation()
    prs.slide_width = Inches(slide_w)
    prs.slide_height = Inches(slide_h)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    c = Canvas(slide, ox=0.0, oy=0.0, w=slide_w, h=slide_h, font_scale=1.48)
    draw_fn(c)
    prs.save(str(out_path))
    print(f"Saved: {out_path} ({len(slide.shapes)} native editable shapes)")


def build_combined(out_path: Path) -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    # Slide 1: Fig 1 centered
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    w1, h1 = 12.30, 6.675
    c1 = Canvas(s1, ox=(13.333 - w1) / 2, oy=(7.5 - h1) / 2, w=w1, h=h1, font_scale=1.48)
    draw_fig01(c1)
    # Slide 2: Fig 2 centered
    s2 = prs.slides.add_slide(prs.slide_layouts[6])
    w2, h2 = 12.40, 7.012
    c2 = Canvas(s2, ox=(13.333 - w2) / 2, oy=(7.5 - h2) / 2, w=w2, h=h2, font_scale=1.45)
    draw_fig02(c2)
    prs.save(str(out_path))
    print(f"Saved combined pack: {out_path} (Slide 1: {len(s1.shapes)} shapes, Slide 2: {len(s2.shapes)} shapes)")


if __name__ == "__main__":
    build_single(OUT_DIR / "fig01_task_beyond_relevance.pptx", 12.30, 6.675, draw_fig01)
    build_single(OUT_DIR / "fig02_adadepth_method_pipeline.pptx", 12.60, 7.125, draw_fig02)
    build_combined(OUT_DIR / "fig01_fig02_editable_pack.pptx")
