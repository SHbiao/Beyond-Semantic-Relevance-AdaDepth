"""Balanced Top-Venue Hero Figures (Fig. 1 & Fig. 2) calibrated specifically for ACM TOIS acmsmall (5.5 in width):
  - Native 8.2-8.4 in canvas with 9-11.5pt fonts -> prints at crisp 6.5-8.5pt inside 5.5 in single-column PDF!
  - Calm Morandi pastel palette + crisp native vector line-art icons (zero harsh neon contrast)
  - Balanced architectural depth: real scores, verbatim highlighted span S_inc, explicit Path A/B/C definitions,
    and explicit dashed feed from Path B's unlabeled prevalence anchor pi_L into the decision diamond.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Polygon, Rectangle, Arc

OUT_DIR = Path(r"d:\工作文件\学术\Event_Linking\exp_s2_hn_stories\tois_upgrade\results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",  # keep every label as live editable text in Illustrator/Inkscape/Figma/PowerPoint!
})

# Calm Morandi / Nordic Pastel Palette
C_INK      = "#1E293B"
C_MUTED    = "#52637A"
C_BORDER   = "#C4D1DF"

C_BLUE_BG  = "#E9F1FA"
C_BLUE_BD  = "#9EBAD8"
C_BLUE_DK  = "#234A78"
C_BLUE_HDR = "#5C80A8"

C_SAGE_BG  = "#E7F4EC"
C_SAGE_BD  = "#9AC8AD"
C_SAGE_DK  = "#1B5130"

C_ROSE_BG  = "#FBEAEA"
C_ROSE_BD  = "#DFA9A9"
C_ROSE_DK  = "#8F2626"

C_PEACH_BG = "#FDF0DF"
C_PEACH_BD = "#E2B480"
C_PEACH_DK = "#8F3D1B"

C_SLATE_BG = "#F3F6FA"
C_TRAP_BG  = "#DDE5EF"


def _ar(ax) -> float:
    w, h = ax.get_figure().get_size_inches()
    return float(w / h)


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec=C_BORDER, lw=1.1, r=0.018, ls="-", zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.35, ls="-", rad=0.0, zorder=5):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.0,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(arr)


def circ(ax, cx, cy, rx, fc="#FFFFFF", ec=C_INK, lw=1.2, zorder=7):
    ry = rx * _ar(ax)
    e = Ellipse((cx, cy), width=2 * rx, height=2 * ry, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(e)
    return ry


def badge_check(ax, cx, cy, rx=0.012, fc="#2F855A", zorder=9):
    ry = circ(ax, cx, cy, rx, fc=fc, ec="#FFFFFF", lw=1.0, zorder=zorder)
    ax.plot(
        [cx - rx * 0.44, cx - rx * 0.08, cx + rx * 0.48],
        [cy - ry * 0.02, cy - ry * 0.36, cy + ry * 0.38],
        color="#FFFFFF", lw=1.6, solid_capstyle="round", zorder=zorder + 1,
    )


def badge_cross(ax, cx, cy, rx=0.012, fc="#B84A4A", zorder=9):
    ry = circ(ax, cx, cy, rx, fc=fc, ec="#FFFFFF", lw=1.0, zorder=zorder)
    dx, dy = rx * 0.38, ry * 0.38
    ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color="#FFFFFF", lw=1.6, solid_capstyle="round", zorder=zorder + 1)
    ax.plot([cx - dx, cx + dx], [cy + dy, cy - dy], color="#FFFFFF", lw=1.6, solid_capstyle="round", zorder=zorder + 1)


# ============================================================================
# CRISP VECTOR LINE-ART ICONS
# ============================================================================
def icon_doc(ax, cx, cy, s=0.025, color=C_INK, zorder=7):
    ar = _ar(ax)
    w, h = s, s * 1.25 * ar
    x0, y0 = cx - w / 2, cy - h / 2
    pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h * 0.76), (x0 + w * 0.72, y0 + h), (x0, y0 + h)]
    ax.add_patch(Polygon(pts, closed=True, facecolor="#FFFFFF", edgecolor=color, lw=1.2, zorder=zorder))
    ax.plot([x0 + w * 0.72, x0 + w * 0.72, x0 + w], [y0 + h, y0 + h * 0.76, y0 + h * 0.76], color=color, lw=1.0, zorder=zorder + 1)
    for dy, frac in [(0.56, 0.56), (0.38, 0.62), (0.20, 0.42)]:
        ax.plot([x0 + w * 0.18, x0 + w * (0.18 + frac)], [y0 + h * dy, y0 + h * dy], color=color, lw=1.0, solid_capstyle="round", zorder=zorder + 1)


def icon_calendar(ax, cx, cy, s=0.025, color=C_INK, zorder=7):
    ar = _ar(ax)
    w, h = s * 1.05, s * 1.05 * ar
    x0, y0 = cx - w / 2, cy - h / 2
    rbox(ax, x0, y0, w, h * 0.88, fc="#FFFFFF", ec=color, lw=1.2, r=0.004, zorder=zorder)
    ax.add_patch(Rectangle((x0, y0 + h * 0.62), w, h * 0.26, facecolor=C_BLUE_BD, edgecolor=color, lw=1.0, zorder=zorder + 1))
    for rx_f in (0.28, 0.72):
        ax.plot([x0 + w * rx_f, x0 + w * rx_f], [y0 + h * 0.82, y0 + h * 1.0], color=color, lw=1.3, solid_capstyle="round", zorder=zorder + 2)
    for gx in (0.26, 0.50, 0.74):
        for gy in (0.22, 0.42):
            circ(ax, x0 + w * gx, y0 + h * gy, s * 0.055, fc=color, ec="none", zorder=zorder + 2)


def icon_rocket(ax, cx, cy, s=0.022, color=C_INK, zorder=7):
    ar = _ar(ax)
    pts_body = np.array([[0.0, 0.55], [0.22, 0.22], [0.22, -0.30], [0.0, -0.45], [-0.22, -0.30], [-0.22, 0.22]])
    ang = -np.pi / 4
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    p = pts_body @ R.T
    p[:, 0] = cx + p[:, 0] * s * 1.15
    p[:, 1] = cy + p[:, 1] * s * 1.15 * ar
    ax.add_patch(Polygon(p, closed=True, facecolor="#FFFFFF", edgecolor=color, lw=1.15, zorder=zorder))
    wpt = np.array([0.0, 0.08]) @ R.T
    circ(ax, cx + wpt[0] * s * 1.15, cy + wpt[1] * s * 1.15 * ar, s * 0.10, fc=C_BLUE_BD, ec=color, lw=0.8, zorder=zorder + 1)


def icon_fence_reject(ax, cx, cy, s=0.044, color=C_ROSE_DK, zorder=7):
    ar = _ar(ax)
    w, h = s, s * 0.62 * ar
    x0, y0 = cx - w / 2, cy - h / 2
    for ry in (0.30, 0.68):
        ax.plot([x0 - w * 0.05, x0 + w * 1.05], [y0 + h * ry, y0 + h * ry], color=color, lw=1.5, solid_capstyle="round", zorder=zorder)
    for rx in (0.12, 0.37, 0.63, 0.88):
        px = x0 + w * rx
        ax.plot([px, px], [y0 + h * 0.05, y0 + h * 0.92], color=color, lw=1.9, solid_capstyle="round", zorder=zorder + 1)
    badge_cross(ax, x0 + w * 0.95, y0 + h * 0.14, rx=0.011, fc="#B84A4A", zorder=zorder + 3)


def icon_magnifier_tree(ax, cx, cy, s=0.048, zorder=7):
    ar = _ar(ax)
    gx, gy = cx - s * 0.30, cy + s * 0.12 * ar
    gr = s * 0.17
    gry = circ(ax, gx, gy, gr, fc="#FFFFFF", ec=C_INK, lw=1.35, zorder=zorder + 1)
    ax.plot([gx - gr * 0.70, gx - gr * 1.45], [gy - gry * 0.70, gy - gry * 1.45], color=C_INK, lw=1.9, solid_capstyle="round", zorder=zorder + 1)
    tx = cx + s * 0.20
    top_y, bot_y = cy + s * 0.24 * ar, cy - s * 0.24 * ar
    lx, rx_n = tx - s * 0.20, tx + s * 0.20
    ax.plot([tx, lx], [top_y, bot_y], color=C_MUTED, lw=1.3, zorder=zorder)
    ax.plot([tx, rx_n], [top_y, bot_y], color=C_MUTED, lw=1.3, zorder=zorder)
    circ(ax, tx, top_y, s * 0.11, fc=C_BLUE_BG, ec=C_INK, lw=1.2, zorder=zorder + 1)
    circ(ax, lx, bot_y, s * 0.11, fc=C_SAGE_BG, ec=C_INK, lw=1.2, zorder=zorder + 1)
    badge_cross(ax, rx_n, bot_y, rx=s * 0.15, fc="#B84A4A", zorder=zorder + 2)


def icon_highlighted_card(ax, cx, cy, s=0.046, zorder=7):
    ar = _ar(ax)
    w, h = s * 1.05, s * 0.72 * ar
    x0, y0 = cx - w / 2, cy - h / 2
    rbox(ax, x0, y0, w, h, fc="#FFFFFF", ec=C_INK, lw=1.25, r=0.007, zorder=zorder)
    ax.plot([x0 + w * 0.14, x0 + w * 0.84], [y0 + h * 0.74, y0 + h * 0.74], color="#94A3B8", lw=1.6, solid_capstyle="round", zorder=zorder + 1)
    rbox(ax, x0 + w * 0.12, y0 + h * 0.39, w * 0.74, h * 0.20, fc="#FDE68A", ec="#D97706", lw=0.7, r=0.004, zorder=zorder + 1)
    ax.plot([x0 + w * 0.14, x0 + w * 0.56], [y0 + h * 0.20, y0 + h * 0.20], color="#94A3B8", lw=1.6, solid_capstyle="round", zorder=zorder + 1)
    badge_check(ax, x0 + w * 0.94, y0 + h * 0.12, rx=0.0115, fc="#2F855A", zorder=zorder + 3)


def icon_graph_nodes(ax, cx, cy, s=0.028, color=C_SAGE_DK, zorder=7):
    ar = _ar(ax)
    pts = [(-0.42, 0.32), (0.42, 0.32), (0.0, 0.0), (-0.42, -0.32), (0.42, -0.32)]
    for x, y in pts:
        if (x, y) != (0.0, 0.0):
            ax.plot([cx, cx + x * s], [cy, cy + y * s * ar], color=color, lw=1.2, zorder=zorder)
    for x, y in pts:
        circ(ax, cx + x * s, cy + y * s * ar, s * 0.13, fc="#FFFFFF", ec=color, lw=1.15, zorder=zorder + 1)


def icon_cylinder(ax, cx, cy, s=0.023, color=C_BLUE_DK, zorder=7):
    ar = _ar(ax)
    w, h = s * 1.15, s * 1.25 * ar
    x0, y0 = cx - w / 2, cy - h / 2
    ax.plot([x0, x0], [y0 + h * 0.16, y0 + h * 0.84], color=color, lw=1.2, zorder=zorder)
    ax.plot([x0 + w, x0 + w], [y0 + h * 0.16, y0 + h * 0.84], color=color, lw=1.2, zorder=zorder)
    ax.add_patch(Ellipse((cx, y0 + h * 0.84), w, h * 0.30, facecolor="#FFFFFF", edgecolor=color, lw=1.15, zorder=zorder + 2))
    for yf in (0.58, 0.36, 0.16):
        ax.add_patch(Arc((cx, y0 + h * yf), w, h * 0.28, theta1=180, theta2=360, edgecolor=color, lw=1.15, zorder=zorder + 1))


def icon_speech_bubble(ax, cx, cy, s=0.026, color=C_PEACH_DK, zorder=7):
    ar = _ar(ax)
    w, h = s * 1.20, s * 0.88 * ar
    x0, y0 = cx - w / 2, cy - h * 0.38
    rbox(ax, x0, y0, w, h, fc="#FFFFFF", ec=color, lw=1.2, r=0.007, zorder=zorder)
    tail = [(x0 + w * 0.22, y0 + 0.002), (x0 + w * 0.15, y0 - h * 0.28), (x0 + w * 0.42, y0 + 0.002)]
    ax.add_patch(Polygon(tail, closed=True, facecolor="#FFFFFF", edgecolor=color, lw=1.1, zorder=zorder - 1))
    ax.plot([x0 + w * 0.23, x0 + w * 0.40], [y0 + 0.001, y0 + 0.001], color="#FFFFFF", lw=2.0, zorder=zorder + 1)
    for dx in (-0.22, 0.0, 0.22):
        circ(ax, cx + w * dx, y0 + h * 0.50, s * 0.075, fc=color, ec="none", zorder=zorder + 2)


def icon_funnel(ax, cx, cy, s=0.021, color=C_BLUE_DK, zorder=7):
    ar = _ar(ax)
    w, h = s * 1.0, s * 0.95 * ar
    pts = [
        (cx - w * 0.50, cy + h * 0.48), (cx + w * 0.50, cy + h * 0.48),
        (cx + w * 0.14, cy + h * 0.02), (cx + w * 0.14, cy - h * 0.48),
        (cx - w * 0.14, cy - h * 0.36), (cx - w * 0.14, cy + h * 0.02),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor="#FFFFFF", edgecolor=color, lw=1.15, zorder=zorder))


def icon_shield_check(ax, cx, cy, s=0.023, color=C_INK, zorder=7):
    ar = _ar(ax)
    w, h = s * 0.95, s * 1.15 * ar
    pts = [
        (cx, cy + h * 0.52), (cx + w * 0.48, cy + h * 0.34), (cx + w * 0.42, cy - h * 0.12),
        (cx, cy - h * 0.52), (cx - w * 0.42, cy - h * 0.12), (cx - w * 0.48, cy + h * 0.34),
    ]
    ax.add_patch(Polygon(pts, closed=True, facecolor="#FFFFFF", edgecolor=color, lw=1.25, zorder=zorder))
    ax.plot([cx - w * 0.18, cx - w * 0.03, cx + w * 0.22], [cy - h * 0.02, cy - h * 0.18, cy + h * 0.16],
            color="#2F855A", lw=1.55, solid_capstyle="round", zorder=zorder + 1)


# ============================================================================
# FIGURE 1: BALANCED, LARGE-FONT, ICON-LED TASK DEFINITION (8.2 x 4.45 in)
# ============================================================================
def make_fig01_task_beyond_relevance() -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.45), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---- LEFT PANEL: Event Ontology H ----
    rbox(ax, 0.010, 0.025, 0.280, 0.950, fc="#FAFCFF", ec=C_BORDER, lw=1.15, r=0.020, zorder=1)
    ax.text(0.150, 0.928, "Event Ontology $\\mathcal{H}$", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=C_INK, zorder=5)

    # Storyline
    rbox(ax, 0.028, 0.720, 0.244, 0.150, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.2, r=0.016, zorder=3)
    icon_doc(ax, 0.062, 0.795, s=0.026, color=C_BLUE_DK, zorder=6)
    ax.text(0.168, 0.822, "STORYLINE", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_INK, zorder=6)
    ax.text(0.168, 0.764, "SL24_STARLINER\n(Jun 2024–Mar 2025)", ha="center", va="center", fontsize=7.6, color=C_MUTED, linespacing=1.18, zorder=6)

    arrow(ax, 0.150, 0.720, 0.150, 0.628, color="#475569", lw=1.4)
    ax.text(0.164, 0.674, "$\\pi_E(e)=s$", ha="left", va="center", fontsize=8.4, fontweight="bold", color=C_BLUE_DK)

    # Episode
    rbox(ax, 0.028, 0.458, 0.244, 0.164, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.2, r=0.016, zorder=3)
    icon_calendar(ax, 0.062, 0.540, s=0.027, color=C_BLUE_DK, zorder=6)
    ax.text(0.168, 0.576, "EPISODE $e$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_INK, zorder=6)
    ax.text(0.168, 0.510, "EP24_08: Uncrewed\nreturn & landing", ha="center", va="center", fontsize=7.7, color=C_MUTED, linespacing=1.20, zorder=6)

    # Fork arrows pi_A -> a1, a2
    ax.plot([0.150, 0.150], [0.458, 0.392], color="#475569", lw=1.35, zorder=4)
    ax.plot([0.088, 0.212], [0.392, 0.392], color="#475569", lw=1.35, zorder=4)
    arrow(ax, 0.088, 0.392, 0.088, 0.335, color="#475569", lw=1.35)
    arrow(ax, 0.212, 0.392, 0.212, 0.335, color="#475569", lw=1.35)
    ax.text(0.164, 0.425, "$\\pi_A(a_k)=e$", ha="left", va="center", fontsize=8.2, fontweight="bold", color=C_SAGE_DK)

    # Atomic a1 & a2 (soft sage, with explicit Delta chips!)
    rbox(ax, 0.024, 0.105, 0.122, 0.224, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=1.2, r=0.014, zorder=3)
    icon_rocket(ax, 0.085, 0.285, s=0.022, color=C_SAGE_DK, zorder=6)
    ax.text(0.085, 0.228, "ATOMIC $a_1$", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_INK, zorder=6)
    rbox(ax, 0.032, 0.118, 0.106, 0.082, fc="#FFFFFF", ec=C_SAGE_BD, lw=0.8, r=0.008, zorder=4)
    ax.text(0.085, 0.159, "$\\Delta_1$: Aug 24\nCrew-9 ruling", ha="center", va="center", fontsize=7.3, color=C_SAGE_DK, linespacing=1.18, zorder=6)

    rbox(ax, 0.154, 0.105, 0.122, 0.224, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=1.2, r=0.014, zorder=3)
    icon_rocket(ax, 0.215, 0.285, s=0.022, color=C_SAGE_DK, zorder=6)
    ax.text(0.215, 0.228, "ATOMIC $a_2$", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_INK, zorder=6)
    rbox(ax, 0.162, 0.118, 0.106, 0.082, fc="#FFFFFF", ec=C_SAGE_BD, lw=0.8, r=0.008, zorder=4)
    ax.text(0.215, 0.159, "$\\Delta_2$: Sep 7\nempty landing", ha="center", va="center", fontsize=7.3, color=C_SAGE_DK, linespacing=1.18, zorder=6)

    ax.text(0.150, 0.060, "Frozen 3-Level Registry", ha="center", va="center", fontsize=7.9, color=C_MUTED, style="italic")

    # ---- RIGHT PANEL: 3 SUBSTANTIVE PASTEL CASE STRIPS + PRINCIPLE BAR ----
    sx, sw = 0.305, 0.685

    # Case 1: Open-Set Reject (Soft Rose)
    y1, h1 = 0.745, 0.230
    rbox(ax, sx, y1, sw, h1, fc="#FDF4F4", ec=C_ROSE_BD, lw=1.15, r=0.018, zorder=2)
    ax.text(sx + 0.018, y1 + 0.178, "Case 1 · OUT-OF-SCOPE", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_ROSE_DK)
    icon_fence_reject(ax, sx + 0.062, y1 + 0.082, s=0.052, color=C_ROSE_DK)
    ax.text(sx + 0.126, y1 + 0.118, "\"Boeing faces new safety alert over\nearlier generation of 737s\"",
            ha="left", va="center", fontsize=8.5, style="italic", color=C_INK, linespacing=1.22)
    ax.text(sx + 0.126, y1 + 0.040, "Hard Neg. (HNS_0043): entity overlap, unregistered",
            ha="left", va="center", fontsize=7.5, color=C_MUTED)
    arrow(ax, sx + 0.494, y1 + 0.108, sx + 0.528, y1 + 0.108, color="#475569", lw=1.45)
    rbox(ax, sx + 0.534, y1 + 0.042, 0.136, 0.136, fc=C_ROSE_BG, ec=C_ROSE_BD, lw=1.1, r=0.014, zorder=4)
    ax.text(sx + 0.602, y1 + 0.110, "REJECT\nNONE", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_ROSE_DK, linespacing=1.22, zorder=5)

    # Case 2: Over-Descent Trap (Soft Peach — Taller to fit explicit BGE vs AdaDepth visual contrast!)
    y2, h2 = 0.432, 0.292
    rbox(ax, sx, y2, sw, h2, fc="#FEF7EE", ec=C_PEACH_BD, lw=1.3, r=0.018, zorder=2)
    ax.text(sx + 0.018, y2 + 0.244, "Case 2 · OVER-DESCENT TRAP (66.4% of Errors)", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_PEACH_DK)
    icon_magnifier_tree(ax, sx + 0.062, y2 + 0.122, s=0.054)
    ax.text(sx + 0.126, y2 + 0.180, "\"NASA's Starliner decision was the right one,\nbut it's a crushing blow for Boeing\"  (HNS_0030)",
            ha="left", va="center", fontsize=8.3, style="italic", color=C_INK, linespacing=1.20)
    # Two side-by-side compact real-score chips (clean padding, zero overlap)
    rbox(ax, sx + 0.118, y2 + 0.026, 0.180, 0.092, fc=C_ROSE_BG, ec=C_ROSE_BD, lw=0.9, r=0.010, zorder=4)
    ax.text(sx + 0.208, y2 + 0.072, "BGE: 0.595 $>$ 0.572\nOver-descends ($a_1$)",
            ha="center", va="center", fontsize=7.0, color=C_ROSE_DK, fontweight="bold", linespacing=1.24, zorder=5)
    rbox(ax, sx + 0.306, y2 + 0.026, 0.180, 0.092, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=0.9, r=0.010, zorder=4)
    ax.text(sx + 0.396, y2 + 0.072, "AdaDepth: $S=-0.13$\nNo $\\Delta_1$ $\\Rightarrow$ Stops",
            ha="center", va="center", fontsize=7.0, color=C_SAGE_DK, fontweight="bold", linespacing=1.24, zorder=5)

    arrow(ax, sx + 0.494, y2 + 0.135, sx + 0.528, y2 + 0.135, color="#475569", lw=1.45)
    rbox(ax, sx + 0.534, y2 + 0.066, 0.136, 0.142, fc=C_PEACH_BG, ec=C_PEACH_BD, lw=1.1, r=0.014, zorder=4)
    ax.text(sx + 0.602, y2 + 0.137, "BACKOFF\nEPISODE $e$", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_PEACH_DK, linespacing=1.22, zorder=5)

    # Case 3: Verified Atomic Descent (Soft Sage — wrapped 2-line verbatim gold span!)
    y3, h3 = 0.152, 0.258
    rbox(ax, sx, y3, sw, h3, fc="#F2F9F4", ec=C_SAGE_BD, lw=1.15, r=0.018, zorder=2)
    ax.text(sx + 0.018, y3 + 0.214, "Case 3 · VERIFIED DESCENT (Verbatim Span $S_{\\mathrm{inc}}$)", ha="left", va="center", fontsize=8.6, fontweight="bold", color=C_SAGE_DK)
    icon_highlighted_card(ax, sx + 0.062, y3 + 0.106, s=0.052)
    ax.text(sx + 0.122, y3 + 0.172, "\"Boeing Starliner,", ha="left", va="center", fontsize=8.2, style="italic", color=C_INK, zorder=6)
    # Two-line soft gold highlight box keeping 100% verbatim span well clear of arrow!
    rbox(ax, sx + 0.122, y3 + 0.076, 0.268, 0.078, fc="#FEF08A", ec="#D9A02B", lw=0.8, r=0.008, zorder=4)
    ax.text(sx + 0.132, y3 + 0.115, "leaving its crew behind,\nlands in New Mexico\"",
            ha="left", va="center", fontsize=8.0, fontweight="bold", style="italic", color="#713F12", linespacing=1.20, zorder=6)
    ax.text(sx + 0.122, y3 + 0.034, "HNS_0174: $S_{\\mathrm{inc}}$ asserts $\\Delta_2$  |  AdaDepth: $S=+1.65\\geq\\hat{\\tau}$",
            ha="left", va="center", fontsize=7.3, color=C_SAGE_DK)

    arrow(ax, sx + 0.494, y3 + 0.122, sx + 0.528, y3 + 0.122, color="#475569", lw=1.45)
    rbox(ax, sx + 0.534, y3 + 0.052, 0.136, 0.142, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=1.1, r=0.014, zorder=4)
    ax.text(sx + 0.602, y3 + 0.123, "KEEP\nATOMIC $a_2$", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_SAGE_DK, linespacing=1.22, zorder=5)

    # Bottom Principle Banner (Soft Blue)
    rbox(ax, sx, 0.025, sw, 0.102, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.1, r=0.014, zorder=2)
    ax.text(sx + sw / 2, 0.076,
            "Principle: Atomic descent requires verbatim $S_{\\mathrm{inc}}$ asserting $\\Delta(e,a)$.",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_INK, zorder=5)

    fig.tight_layout(pad=0.12)
    fig.savefig(OUT_DIR / "fig01_task_beyond_relevance.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig01_task_beyond_relevance.svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig01_task_beyond_relevance.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


# ============================================================================
# FIGURE 2: BALANCED, LARGE-FONT, ARCHITECTURAL ADADEPTH PIPELINE (8.4 x 4.75 in)
# ============================================================================
def make_fig02_adadepth_architecture() -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.75), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # ---- LEFT COLUMN: EVILINK UPSTREAM FUNNEL (Stages 1-2) ----
    lx_c = 0.140
    ax.text(lx_c, 0.960, "EviLink Funnel (Stages 1–2)", ha="center", va="center",
            fontsize=9.6, fontweight="bold", color=C_INK)

    # Post p card
    rbox(ax, 0.026, 0.790, 0.228, 0.126, fc=C_SLATE_BG, ec=C_BLUE_BD, lw=1.2, r=0.016, zorder=3)
    icon_doc(ax, 0.062, 0.853, s=0.025, color=C_INK, zorder=6)
    ax.text(0.160, 0.874, "Incoming Post $p$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_INK, zorder=6)
    ax.text(0.160, 0.822, "text, timestamp, media", ha="center", va="center", fontsize=7.5, color=C_MUTED, zorder=6)
    arrow(ax, lx_c, 0.790, lx_c, 0.720, color="#475569", lw=1.4)

    # Trapezoid 1: Stage 1 Scope Gate (generous width, clean icon spacing)
    t1 = [(0.018, 0.714), (0.262, 0.714), (0.236, 0.562), (0.044, 0.562)]
    ax.add_patch(Polygon(t1, closed=True, facecolor=C_TRAP_BG, edgecolor=C_BLUE_BD, lw=1.2, zorder=3))
    icon_funnel(ax, 0.064, 0.656, s=0.020, color=C_BLUE_DK, zorder=6)
    ax.text(0.160, 0.664, "Stage 1: Scope", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_INK, zorder=6)
    ax.text(0.140, 0.600, "Storyline / Episode only", ha="center", va="center", fontsize=7.3, color=C_MUTED, zorder=6)

    # Clean single L-elbow NONE exit
    ax.plot([0.031, 0.018, 0.018], [0.638, 0.638, 0.548], color=C_ROSE_DK, lw=1.2, zorder=3)
    arrow(ax, 0.018, 0.556, 0.018, 0.532, color=C_ROSE_DK, lw=1.2)
    rbox(ax, 0.002, 0.478, 0.070, 0.052, fc=C_ROSE_BG, ec=C_ROSE_BD, lw=1.0, r=0.010, zorder=4)
    ax.text(0.037, 0.504, "NONE", ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_ROSE_DK, zorder=5)

    arrow(ax, lx_c, 0.562, lx_c, 0.490, color="#475569", lw=1.4)

    # Trapezoid 2: Stage 2 Path Decode
    t2 = [(0.032, 0.484), (0.248, 0.484), (0.222, 0.332), (0.058, 0.332)]
    ax.add_patch(Polygon(t2, closed=True, facecolor=C_TRAP_BG, edgecolor=C_BLUE_BD, lw=1.2, zorder=3))
    ax.text(lx_c, 0.432, "Stage 2: Decode", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_INK, zorder=6)
    ax.text(lx_c, 0.372, "EviLink-G / Top-1 Gen.", ha="center", va="center", fontsize=7.3, color=C_MUTED, zorder=6)

    # Clean side exit for Coarse stops
    ax.plot([0.045, 0.032, 0.032], [0.408, 0.408, 0.312], color=C_SAGE_DK, lw=1.15, zorder=3)
    arrow(ax, 0.032, 0.320, 0.032, 0.296, color=C_SAGE_DK, lw=1.15)
    rbox(ax, 0.002, 0.228, 0.086, 0.066, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=1.0, r=0.010, zorder=4)
    ax.text(0.045, 0.261, "Coarse\n(SL / Ep)", ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_SAGE_DK, linespacing=1.15, zorder=5)

    arrow(ax, lx_c, 0.332, lx_c, 0.266, color="#475569", lw=1.4)

    # Crisp mini 3-node candidate tree (e -> a1, a2)
    e_y, a_y = 0.222, 0.106
    a1_x, a2_x = 0.086, 0.194
    ax.plot([lx_c, a1_x], [e_y, a_y], color=C_INK, lw=1.4, zorder=4)
    ax.plot([lx_c, a2_x], [e_y, a_y], color="#94A3B8", lw=1.3, zorder=4)
    circ(ax, lx_c, e_y, 0.024, fc="#FFFFFF", ec=C_INK, lw=1.4, zorder=6)
    ax.text(lx_c, e_y, "$e$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_INK, zorder=7)
    circ(ax, a1_x, a_y, 0.024, fc=C_SAGE_BG, ec=C_SAGE_DK, lw=1.4, zorder=6)
    ax.text(a1_x, a_y, "$a_1$", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_SAGE_DK, zorder=7)
    circ(ax, a2_x, a_y, 0.024, fc="#FFFFFF", ec="#94A3B8", lw=1.3, zorder=6)
    ax.text(a2_x, a_y, "$a_2$", ha="center", va="center", fontsize=9.2, color=C_MUTED, zorder=7)
    ax.text(lx_c, 0.032, "Leaf Candidates $\\mathcal{C}_{\\mathrm{leaf}}=\\{(p,e,a)\\}$",
            ha="center", va="center", fontsize=7.6, color=C_MUTED, style="italic")

    # Clean orthogonal bridge from mini-tree to Stage 3 AdaDepth
    bx = 0.276
    ax.plot([0.232, bx, bx], [0.106, 0.106, 0.775], color="#475569", lw=1.4, zorder=4)
    arrow(ax, bx, 0.775, 0.316, 0.775, color="#475569", lw=1.4)

    # ---- RIGHT CONTAINER: STAGE 3 ADADEPTH (ZERO PARAMETERS, ZERO GOLD) ----
    rx0, ry0, rw, rh = 0.296, 0.022, 0.692, 0.920
    rbox(ax, rx0, ry0, rw, rh, fc="#FFFFFF", ec="#B6C6D8", lw=1.3, r=0.022, ls="--", zorder=1)
    rbox(ax, rx0 + 0.072, 0.910, 0.548, 0.068, fc=C_BLUE_HDR, ec="none", r=0.012, zorder=5)
    ax.text(rx0 + rw / 2, 0.944, "Stage 3: AdaDepth (Zero Params · Zero Target Labels)", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color="#FFFFFF", zorder=6)

    # Three Rich Parallel Pastel Cards (Path A, Path B, Path C)
    pw, ph, py = 0.208, 0.262, 0.625
    px_list = [rx0 + 0.018, rx0 + 0.242, rx0 + 0.466]

    # Path A: Card-Intrinsic Gap Gate (Soft Sage)
    rbox(ax, px_list[0], py, pw, ph, fc=C_SAGE_BG, ec=C_SAGE_BD, lw=1.25, r=0.016, zorder=3)
    ax.text(px_list[0] + pw / 2, py + 0.230, "Path A · Gap Gate", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_INK, zorder=6)
    icon_graph_nodes(ax, px_list[0] + pw / 2, py + 0.158, s=0.029, color=C_SAGE_DK, zorder=6)
    ax.text(px_list[0] + pw / 2, py + 0.082, "$w_{\\mathrm{gap}} = 0.5\\,\\mathbb{I}[|\\mathcal{A}_e|\\geq 2]$\n$+\\,0.5\\,d_{\\mathrm{lex}}(e,a)$",
            ha="center", va="center", fontsize=7.6, color=C_SAGE_DK, linespacing=1.24, zorder=6)
    ax.text(px_list[0] + pw / 2, py + 0.024, "Offline ontology (0 text)", ha="center", va="center", fontsize=7.1, color=C_MUTED, zorder=6)

    # Path B: 3-Null Representation & Prevalence Anchor (Soft Ice Blue)
    rbox(ax, px_list[1], py, pw, ph, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.25, r=0.016, zorder=3)
    ax.text(px_list[1] + pw / 2, py + 0.230, "Path B · 3-Null Rep.", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_INK, zorder=6)
    icon_cylinder(ax, px_list[1] + pw / 2, py + 0.160, s=0.024, color=C_BLUE_DK, zorder=6)
    ax.text(px_list[1] + pw / 2, py + 0.095, "$L_{\\mathrm{cal}} = m - \\mathbb{E}_{\\mathcal{U}_0}[m]$",
            ha="center", va="center", fontsize=7.9, color=C_BLUE_DK, zorder=6)
    # Highlighted Prevalence Anchor sub-chip inside Path B!
    rbox(ax, px_list[1] + 0.012, py + 0.014, pw - 0.024, 0.056, fc="#FFFFFF", ec=C_BLUE_BD, lw=0.9, r=0.008, zorder=4)
    ax.text(px_list[1] + pw / 2, py + 0.042, "Anchor $\\hat{\\pi}_L = \\mathrm{mean}(L_{\\mathrm{cal}}\\geq 0)$",
            ha="center", va="center", fontsize=7.1, fontweight="bold", color=C_BLUE_DK, zorder=6)

    # Path C: Prompt Log-Odds (Soft Peach)
    rbox(ax, px_list[2], py, pw, ph, fc=C_PEACH_BG, ec=C_PEACH_BD, lw=1.25, r=0.016, zorder=3)
    ax.text(px_list[2] + pw / 2, py + 0.230, "Path C · Log-Odds", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_INK, zorder=6)
    icon_speech_bubble(ax, px_list[2] + pw / 2, py + 0.160, s=0.027, color=C_PEACH_DK, zorder=6)
    ax.text(px_list[2] + pw / 2, py + 0.082, "SymDiff ($s_C - s_P$)\n& Direct$_{AB}$ ($\\log P_B/P_A$)",
            ha="center", va="center", fontsize=7.5, color=C_PEACH_DK, linespacing=1.24, zorder=6)
    ax.text(px_list[2] + pw / 2, py + 0.024, "$\\Delta$-span faithful (1-pass)", ha="center", va="center", fontsize=7.1, color=C_MUTED, zorder=6)

    # Converging orthogonal connectors from A, B, C into Fusion Box
    cx_mid = rx0 + rw / 2
    bus_y = 0.588
    for px in px_list:
        ax.plot([px + pw / 2, px + pw / 2], [py, bus_y], color="#475569", lw=1.3, zorder=4)
    ax.plot([px_list[0] + pw / 2, px_list[2] + pw / 2], [bus_y, bus_y], color="#475569", lw=1.3, zorder=4)
    arrow(ax, cx_mid, bus_y, cx_mid, 0.546, color="#475569", lw=1.4)

    # Gap-Weighted Fusion Box
    fw, fh, fy = 0.656, 0.126, 0.415
    rbox(ax, rx0 + 0.018, fy, fw, fh, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.25, r=0.016, zorder=3)
    ax.text(cx_mid, fy + 0.088, "Gap-Weighted Fusion (Robust MAD Standardization)", ha="center", va="center",
            fontsize=9.3, fontweight="bold", color=C_INK, zorder=6)
    ax.text(cx_mid, fy + 0.036, "$S_{\\mathrm{AdaDepth}} = (1 - w_{\\mathrm{gap}})\\,z(L_{\\mathrm{cal}}) + w_{\\mathrm{gap}}\\cdot 0.5(z_{\\mathrm{Sym}} + z_{\\mathrm{Dir}})$",
            ha="center", va="center", fontsize=8.8, color=C_BLUE_DK, zorder=6)

    # Explicit dashed blue feed from Path B's Anchor chip (around the right edge of Fusion) to Decision Diamond!
    # Actually route cleanly along the right margin inside Stage 3? Even cleaner: route straight down left of center or show crisp dashed arrow from Fusion right to diamond!
    # Wait: route cleanly from Path B bottom-right -> down right margin of Fusion? No, Path B is in the center!
    # Let's place a super clean dashed blue elbow from Path B's anchor chip (right side x=px1+pw-0.012, y=py+0.042) to right of diamond? No, it would cross Path C's vertical line.
    # Cleanest zero-crossing visual: put a compact dashed pill right below the diamond labeled "Null Anchor \hat{\pi}_L (Path B) -> \hat{\tau}_{Ada} = Q_{1-\hat{\pi}_L}(S)" with a tiny upward dashed arrow into the diamond!

    # Arrow down to Decision Diamond
    arrow(ax, cx_mid, fy, cx_mid, 0.368, color="#475569", lw=1.4)

    # Decision Diamond: S >= tau_Ada
    dy_c = 0.310
    dw, dh = 0.095, 0.056
    diamond = [(cx_mid, dy_c + dh), (cx_mid + dw, dy_c), (cx_mid, dy_c - dh), (cx_mid - dw, dy_c)]
    ax.add_patch(Polygon(diamond, closed=True, facecolor=C_SLATE_BG, ec="#64748B", lw=1.3, zorder=4))
    ax.text(cx_mid, dy_c, "$S_{\\mathrm{Ada}} \\geq \\hat{\\tau}_{\\mathrm{Ada}}$", ha="center", va="center",
            fontsize=8.9, fontweight="bold", color=C_INK, zorder=6)

    # Clean null-anchor chip right beneath the diamond with upward dashed feed arrow!
    rbox(ax, cx_mid - 0.112, 0.148, 0.224, 0.074, fc="#F0F6FC", ec=C_BLUE_BD, lw=0.95, r=0.010, ls="--", zorder=4)
    ax.text(cx_mid, 0.185, "Path B Null Anchor $\\hat{\\pi}_L$\n$\\hat{\\tau}_{\\mathrm{Ada}} = Q_{1-\\hat{\\pi}_L}(S_{\\mathrm{Ada}})$",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_BLUE_DK, linespacing=1.22, zorder=6)
    arrow(ax, cx_mid, 0.222, cx_mid, dy_c - dh - 0.002, color=C_BLUE_DK, lw=1.2, ls="--")

    # Orthogonal branches to KEEP (left) and BACKOFF (right)
    keep_x, bo_x = rx0 + 0.122, rx0 + rw - 0.122
    ax.plot([cx_mid - dw, keep_x], [dy_c, dy_c], color="#475569", lw=1.3, zorder=4)
    arrow(ax, keep_x, dy_c, keep_x, 0.244, color="#475569", lw=1.35)
    ax.plot([cx_mid + dw, bo_x], [dy_c, dy_c], color="#475569", lw=1.3, zorder=4)
    arrow(ax, bo_x, dy_c, bo_x, 0.244, color="#475569", lw=1.35)
    ax.text((cx_mid - dw + keep_x) / 2, dy_c + 0.020, "Yes", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_BLUE_DK)
    ax.text((cx_mid + dw + bo_x) / 2, dy_c + 0.020, "No", ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_PEACH_DK)

    # KEEP pill (Soft Blue) & BACKOFF pill (Soft Peach)
    btn_w, btn_h, btn_y = 0.208, 0.094, 0.146
    rbox(ax, keep_x - btn_w / 2, btn_y, btn_w, btn_h, fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.25, r=0.015, zorder=3)
    badge_check(ax, keep_x - 0.072, btn_y + 0.060, rx=0.012, fc="#3B82B6", zorder=6)
    ax.text(keep_x + 0.016, btn_y + 0.062, "KEEP", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_BLUE_DK, zorder=6)
    ax.text(keep_x, btn_y + 0.024, "atomic_exact $(s,e,a)$", ha="center", va="center", fontsize=7.5, color=C_INK, zorder=6)

    rbox(ax, bo_x - btn_w / 2, btn_y, btn_w, btn_h, fc=C_PEACH_BG, ec=C_PEACH_BD, lw=1.25, r=0.015, zorder=3)
    badge_cross(ax, bo_x - 0.076, btn_y + 0.060, rx=0.012, fc="#B56537", zorder=6)
    ax.text(bo_x + 0.014, btn_y + 0.062, "BACKOFF", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_PEACH_DK, zorder=6)
    ax.text(bo_x, btn_y + 0.024, "episode_only $(s,e,\\varnothing)$", ha="center", va="center", fontsize=7.5, color=C_INK, zorder=6)

    # Arrows down to Legal-Path Validator
    arrow(ax, keep_x, btn_y, keep_x, 0.114, color="#475569", lw=1.35)
    arrow(ax, bo_x, btn_y, bo_x, 0.114, color="#475569", lw=1.35)

    # Bottom wide Legal-Path Validator card (clean shield spacing)
    rbox(ax, rx0 + 0.018, 0.040, fw, 0.070, fc=C_SLATE_BG, ec=C_BLUE_BD, lw=1.2, r=0.014, zorder=3)
    icon_shield_check(ax, cx_mid - 0.258, 0.075, s=0.023, color=C_INK, zorder=6)
    ax.text(cx_mid + 0.018, 0.075, "Legal-Path Validator $V_{\\mathcal{H}}$  (Checks $\\pi_E, \\pi_A$ · 0 Violations)",
            ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_INK, zorder=6)

    fig.tight_layout(pad=0.12)
    fig.savefig(OUT_DIR / "fig02_adadepth_method_pipeline.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig02_adadepth_method_pipeline.svg", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig02_adadepth_method_pipeline.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_fig01_task_beyond_relevance()
    make_fig02_adadepth_architecture()
    print("Generated balanced 8.2-inch large-font Fig 1 & Fig 2 in", OUT_DIR)
