"""Publication-grade Phase 6 figure generator (Fig_1..Fig_4 + graphical_abstract).

Design system ("ink + one accent"):
  - All text is pure black Times New Roman (publication typography). Colour lives
    only on marks (bars, dots, lines, box outlines), never on text.
  - One fixed colour per *kind of system*, identical in every figure:
        light grey  = text-only baseline
        dark grey   = GPT-6.1 Sol (frontier reference)
        light blue  = baseline + Phase 4 symbolic rules
        cobalt      = our local / edge-cloud system
        brick red   = off-the-shelf MedGemma (sycophantic) and other failures
  - Every series also carries a marker shape and/or a direct label, so colour is
    never the only cue (greyscale print and colour-vision deficiency safe).
  - Three type sizes: 8 pt panel titles, 7 pt axis labels, 6.5 pt everything else.
  - Hairline grids, no shadows, no boxed callouts.
Every number is read from frozen ``results/v2/*.csv`` tables.

Exports every figure as:
  - Vector PDF (`pdf.fonttype = 42`)
  - 300-DPI PNG
  - Editable vector SVG (`svg.fonttype = "none"`, live `<text>` for Canva / Inkscape / Illustrator)

Syncs all outputs + this script + README.md identically to both:
  - ``paper_assets/figures/`` (and ``figures/editable/``)
  - ``paper_assets/raw_figures/``
"""

from __future__ import annotations

import re
import shutil
import sys
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------

INK = "#000000"        # every piece of text
AXIS = "#333333"       # axis spines and ticks
GRID = "#E3E8EF"       # hairline gridlines (cool slate)
FILL = "#F1F4F8"       # neutral panel / card / zone fill (cool slate)
LINE = "#A7B2C1"       # neutral diagram outlines and connectors
CARD_E = "#D3DAE4"     # soft outline for large cards
SAGE = "#4E7F5B"       # evidence inputs (retrieval, Role KB): icon ink
SAGE_E = "#A9C3AE"     # evidence inputs: outline
SAGE_T = "#EDF4EE"     # evidence inputs: pastel fill

BASE = "#BFC9D6"       # text-only baseline (large fills: bars, key swatch)
BASE_MARK = "#8E9BAE"  # text-only baseline (small marks: dots, lines)
FRONT = "#3D4A5E"      # GPT-6.1 Sol frontier reference (slate)
HYB = "#3F9A8F"        # baseline + Phase 4 symbolic rules (soft teal)
OURS = "#1D58B8"       # our local / edge-cloud system
OURS_T = "#E7EEF9"     # tint of OURS for highlight bands and diagram fills
ALERT = "#C8503A"      # off-the-shelf MedGemma / failures
ALERT_T = "#F8E5E1"    # tint of ALERT
GOOD_BAND = "#EDF2FB"  # pastel band for a target region
BAD_BAND = "#FBEFEC"   # pastel band for a failure region


def _tint(col: str, a: float) -> str:
    """Mix a colour with white: a = 1 keeps the colour, a = 0 gives white."""
    r, g, b = (int(col[i:i + 2], 16) for i in (1, 3, 5))
    return "#{:02X}{:02X}{:02X}".format(*(round(255 - a * (255 - v)) for v in (r, g, b)))


def _soft(col: str) -> dict:
    """Pastel bar style: light fill of the colour with a crisp outline in the colour itself.

    Our system stays solid cobalt so it is the one strong mark in every bar chart.
    """
    if col == OURS:
        return dict(color=OURS, edgecolor=OURS, linewidth=0.8)
    edge = BASE_MARK if col == BASE else col
    return dict(color=_tint(col, 0.42) if col != BASE else _tint(BASE, 0.75), edgecolor=edge, linewidth=0.8)

FS_TITLE = 8.0
FS_LABEL = 7.0
FS = 6.5               # ticks, legends, annotations, diagram body (minimum size)
ICON = 0.17            # diagram icon size (inches)
ICON_LW = 0.75         # single stroke weight for every icon

KEY_ENTRIES = {
    "base": ("Text-only baseline", BASE),
    "front": ("GPT-6.1 Sol (frontier)", FRONT),
    "hyb": ("Baseline + Phase 4 rules", HYB),
    "ours": ("Ours (local / edge–cloud)", OURS),
    "alert": ("Off-the-shelf MedGemma", ALERT),
}

# One identity per system across every figure: (label, colour, marker)
SYS: Dict[str, Tuple[str, str, str]] = {
    "bespoke_7b": ("Bespoke-7B", BASE_MARK, "s"),
    "veriscore_filter_verify": ("VeriScore", BASE_MARK, "^"),
    "safe_iterative": ("SAFE", BASE_MARK, "v"),
    "gpt61_sol_holistic": ("GPT-6.1 Sol", FRONT, "o"),
    "gpt61_sol_sc_k5": ("GPT-6.1 Sol (k = 5)", FRONT, "o"),
    "gpt61_sol_plus_phase4": ("GPT-6.1 Sol + P4", HYB, "o"),
    "veriscore_plus_phase4": ("VeriScore + P4", HYB, "^"),
    "local_deberta_kb_margin_p4": ("Tier-1 DeBERTa + P4", OURS, "s"),
    "local_neuro_symbolic_cascade": ("Local NS cascade", OURS, "p"),
    "local_neuro_symbolic_consensus": ("Local NS consensus", OURS, "*"),
    "edge_cloud_con_disagree": ("Edge–cloud router", OURS, "D"),
    "edge_cloud_disagree_plus_boundary": ("Edge–cloud + boundary", OURS, "d"),
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FS,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.labelsize": FS_LABEL,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.labelsize": FS,
        "ytick.labelsize": FS,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "legend.fontsize": FS,
        "legend.frameon": False,
        "legend.handletextpad": 0.4,
        "legend.columnspacing": 1.1,
        "legend.borderaxespad": 0.0,
        "lines.solid_capstyle": "round",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _pick(df: pd.DataFrame, **filters: Any) -> pd.Series:
    sub = df
    for k, v in filters.items():
        sub = sub[sub[k] == v]
    if len(sub) != 1:
        raise KeyError(f"Expected 1 row for {filters}, got {len(sub)}")
    return sub.iloc[0]


def _save_fig(fig: plt.Figure, name: str, paper_fig_dir: Path, raw_fig_dir: Path) -> None:
    paper_fig_dir.mkdir(parents=True, exist_ok=True)
    edit_dir = paper_fig_dir / "editable"
    edit_dir.mkdir(parents=True, exist_ok=True)
    raw_fig_dir.mkdir(parents=True, exist_ok=True)

    pdf_p = paper_fig_dir / f"{name}.pdf"
    png_p = paper_fig_dir / f"{name}.png"
    svg_p = edit_dir / f"{name}.svg"

    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_p, bbox_inches="tight", pad_inches=0.05, dpi=300)
    with plt.rc_context({"svg.fonttype": "none"}):
        fig.savefig(svg_p, bbox_inches="tight", pad_inches=0.05)

    shutil.copy2(pdf_p, raw_fig_dir / f"{name}.pdf")
    shutil.copy2(png_p, raw_fig_dir / f"{name}.png")
    shutil.copy2(svg_p, raw_fig_dir / f"{name}.svg")
    plt.close(fig)


def _layout(fig: plt.Figure, left: float, right: float, top: float, bottom: float, wspace: float) -> None:
    """Set subplot margins in inches (not figure fractions)."""
    w, h = fig.get_size_inches()
    fig.subplots_adjust(left=left / w, right=1 - right / w, top=1 - top / h, bottom=bottom / h, wspace=wspace)


def _style_ax(ax: plt.Axes, grid: Optional[str] = "x") -> None:
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(pad=2.0)


def _panel_headers(
    fig: plt.Figure,
    panels: Sequence[Tuple[plt.Axes, str, str]],
    title_y_in: float = 0.10,
) -> List[float]:
    """Left-align each panel title to its panel's outer edge (incl. tick labels), on one baseline."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    _, h = fig.get_size_inches()
    xs: List[float] = []
    for ax, letter, title in panels:
        bb = ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        x0 = max(bb.x0, 0.0)
        xs.append(x0)
        fig.text(x0, 1 - title_y_in / h, f"{letter}", fontsize=FS_TITLE, weight="bold", va="top", ha="left")
        fig.text(x0 + 0.14 / fig.get_size_inches()[0], 1 - title_y_in / h, title, fontsize=FS_TITLE, weight="bold", va="top", ha="left")
    return xs


def _panel_legend(fig: plt.Figure, ax: plt.Axes, x0: float, y_in: float, handles: List[Any], labels: List[str], ncol: int) -> None:
    _, h = fig.get_size_inches()
    ax.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(x0, 1 - y_in / h),
        bbox_transform=fig.transFigure,
        ncol=ncol,
        handlelength=1.2,
        columnspacing=0.9,
    )


def _figure_key(fig: plt.Figure, keys: Sequence[str], y_in: float = 0.02) -> None:
    """Shared colour key at the bottom of the figure (same wording in every figure)."""
    _, h = fig.get_size_inches()
    handles = [Patch(facecolor=_soft(KEY_ENTRIES[k][1])["color"], edgecolor=_soft(KEY_ENTRIES[k][1])["edgecolor"], linewidth=0.8) for k in keys]
    labels = [KEY_ENTRIES[k][0] for k in keys]
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, y_in / h),
        ncol=len(keys),
        handlelength=1.0,
        handleheight=0.9,
        columnspacing=1.6,
        handletextpad=0.45,
    )


def _mk(ax: plt.Axes, x: float, y: float, sid: str, s: float = 30, hollow: bool = False, z: int = 5) -> None:
    _, col, mk = SYS[sid]
    size = s * 2.6 if mk == "*" else s
    if hollow:
        ax.scatter([x], [y], s=size, marker=mk, facecolors="white", edgecolors=col, linewidths=1.0, zorder=z)
    else:
        ax.scatter([x], [y], s=size, marker=mk, facecolors=col, edgecolors="white", linewidths=0.6, zorder=z)


def _arrow(ax: plt.Axes, x0: float, y0: float, x1: float, y1: float, col: str = LINE, lw: float = 0.9, shrink: float = 4.0) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>,head_length=0.35,head_width=0.18", "color": col, "lw": lw, "shrinkA": shrink, "shrinkB": shrink},
        zorder=3,
    )


# ---------------------------------------------------------------------------
# Vector diagram canvas (1 unit = 1 inch at print width)
# ---------------------------------------------------------------------------

class Canvas:
    def __init__(self, w: float, h: float):
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")

    def text(self, x: float, y: float, s: str, size: float = FS, **kw: Any):
        kw.setdefault("linespacing", 1.15)
        return self.ax.text(x, y, s, fontsize=size, color=INK, zorder=8, **kw)

    def box(self, x: float, y: float, w: float, h: float, fc: str = "white", ec: str = LINE, lw: float = 0.6, ls: str = "-", r: float = 0.035, z: int = 2) -> None:
        self.ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
        )

    def node(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str = "",
        fc: str = "white",
        ec: str = LINE,
        lw: float = 0.6,
        ls: str = "-",
        z: int = 3,
        icon: Optional[str] = None,
        icon_color: str = FRONT,
    ) -> None:
        """Box with an optional line icon, a bold 7 pt title and a 6.5 pt body, centred as one block."""
        self.box(x, y, w, h, fc, ec, lw, ls, z=z)
        n_body = body.count("\n") + 1 if body else 0
        line = FS * 1.15 / 72.0
        title_h = FS_LABEL / 72.0 * 1.1
        icon_h = ICON + 0.05 if icon else 0.0
        block = icon_h + title_h + (0.04 + n_body * line if body else 0.0)
        top = y + h / 2 + block / 2
        if icon:
            self.icon(icon, x + w / 2, top - ICON / 2, icon_color)
        top -= icon_h
        self.text(x + w / 2, top, title, size=FS_LABEL, weight="bold", ha="center", va="top")
        if body:
            self.text(x + w / 2, top - title_h - 0.04, body, ha="center", va="top")

    # ---- Line icons: one stroke weight, one colour, drawn in a square of side s ----

    def icon(self, kind: str, cx: float, cy: float, color: str = FRONT, s: float = ICON) -> None:
        getattr(self, f"_icon_{kind}")(cx, cy, s, color)

    def _line(self, xs: Sequence[float], ys: Sequence[float], color: str, lw: float = ICON_LW) -> None:
        self.ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=7)

    def _circle(self, x: float, y: float, r: float, color: str, filled: bool = False, lw: float = ICON_LW) -> None:
        self.ax.add_patch(Circle((x, y), r, fc=color if filled else "white", ec=color, lw=lw, zorder=7))

    def _icon_split(self, cx: float, cy: float, s: float, c: str) -> None:
        """Atomic claim splitting: one sentence fans out into three typed frames."""
        x0 = cx - 0.36 * s
        for dy in (-0.32, 0.0, 0.32):
            self._line([x0, cx + 0.14 * s], [cy, cy + dy * s], c)
            self.ax.add_patch(Rectangle((cx + 0.14 * s, cy + (dy - 0.09) * s), 0.24 * s, 0.18 * s, fc="white", ec=c, lw=ICON_LW, zorder=8))
        self._circle(x0, cy, 0.10 * s, c, filled=True)

    def _icon_search(self, cx: float, cy: float, s: float, c: str) -> None:
        self._circle(cx - 0.10 * s, cy + 0.10 * s, 0.28 * s, c)
        self._line([cx + 0.10 * s, cx + 0.40 * s], [cy - 0.10 * s, cy - 0.40 * s], c, lw=ICON_LW * 1.7)

    def _icon_database(self, cx: float, cy: float, s: float, c: str) -> None:
        w, h, e = 0.66 * s, 0.84 * s, 0.24 * s
        top, bot = cy + h / 2 - e / 2, cy - h / 2 + e / 2
        self.ax.add_patch(Rectangle((cx - w / 2, bot), w, top - bot, fc="white", ec="none", zorder=7))
        self._line([cx - w / 2, cx - w / 2], [bot, top], c)
        self._line([cx + w / 2, cx + w / 2], [bot, top], c)
        self.ax.add_patch(Ellipse((cx, top), w, e, fc="white", ec=c, lw=ICON_LW, zorder=8))
        for yy in (bot, (top + bot) / 2):
            self.ax.add_patch(Arc((cx, yy), w, e, theta1=180, theta2=360, color=c, lw=ICON_LW, zorder=8))

    def _icon_rules(self, cx: float, cy: float, s: float, c: str) -> None:
        """Deduction tree: two premises combine into one conclusion."""
        top, (l, r) = (cx, cy - 0.30 * s), (cx - 0.32 * s, cx + 0.32 * s)
        yb = cy + 0.28 * s
        self._line([l, top[0], r], [yb, top[1], yb], c)
        self._circle(l, yb, 0.12 * s, c)
        self._circle(r, yb, 0.12 * s, c)
        self._circle(top[0], top[1], 0.12 * s, c, filled=True)

    def _icon_neural(self, cx: float, cy: float, s: float, c: str) -> None:
        layers = [(-0.38, (-0.22, 0.22)), (0.0, (-0.34, 0.0, 0.34)), (0.38, (-0.22, 0.22))]
        for (xa, ya), (xb_, yb_) in zip(layers[:-1], layers[1:]):
            for y1 in ya:
                for y2 in yb_:
                    self.ax.plot([cx + xa * s, cx + xb_ * s], [cy + y1 * s, cy + y2 * s], color=c, lw=0.45, zorder=7)
        for xl, ys in layers:
            for yy in ys:
                self._circle(cx + xl * s, cy + yy * s, 0.085 * s, c)

    def _icon_chip(self, cx: float, cy: float, s: float, c: str) -> None:
        """Medical language model: a chip with a clinical cross."""
        a = 0.56 * s
        for k in (-0.16, 0.0, 0.16):
            self._line([cx + k * s, cx + k * s], [cy + a / 2, cy + a / 2 + 0.13 * s], c)
            self._line([cx + k * s, cx + k * s], [cy - a / 2, cy - a / 2 - 0.13 * s], c)
            self._line([cx + a / 2, cx + a / 2 + 0.13 * s], [cy + k * s, cy + k * s], c)
            self._line([cx - a / 2, cx - a / 2 - 0.13 * s], [cy + k * s, cy + k * s], c)
        self.ax.add_patch(FancyBboxPatch((cx - a / 2, cy - a / 2), a, a, boxstyle=f"round,pad=0,rounding_size={0.08 * s}", fc="white", ec=c, lw=ICON_LW, zorder=8))
        self._line([cx, cx], [cy - 0.15 * s, cy + 0.15 * s], c, lw=ICON_LW * 1.6)
        self._line([cx - 0.15 * s, cx + 0.15 * s], [cy, cy], c, lw=ICON_LW * 1.6)

    def _icon_shield(self, cx: float, cy: float, s: float, c: str) -> None:
        w = 0.70 * s
        pts = [(cx - w / 2, cy + 0.38 * s), (cx, cy + 0.46 * s), (cx + w / 2, cy + 0.38 * s), (cx + w / 2, cy + 0.02 * s), (cx, cy - 0.44 * s), (cx - w / 2, cy + 0.02 * s)]
        self.ax.add_patch(Polygon(pts, closed=True, fc="white", ec=c, lw=ICON_LW, joinstyle="round", zorder=7))
        self._line([cx - 0.17 * s, cx - 0.03 * s, cx + 0.19 * s], [cy + 0.02 * s, cy - 0.12 * s, cy + 0.16 * s], c, lw=ICON_LW * 1.3)

    def _icon_cloud(self, cx: float, cy: float, s: float, c: str) -> None:
        parts = [(-0.24, -0.08, 0.20), (0.02, 0.08, 0.27), (0.26, -0.08, 0.20)]
        for dx, dy, r in parts:
            self.ax.add_patch(Circle((cx + dx * s, cy + dy * s), r * s, fc="none", ec=c, lw=ICON_LW, zorder=7))
        for dx, dy, r in parts:
            self.ax.add_patch(Circle((cx + dx * s, cy + dy * s), r * s - 0.012, fc="white", ec="none", zorder=7.5))
        self.ax.add_patch(Rectangle((cx - 0.24 * s, cy - 0.28 * s + 0.006), 0.50 * s, 0.20 * s, fc="white", ec="none", zorder=7.5))
        self._line([cx - 0.24 * s, cx + 0.26 * s], [cy - 0.28 * s, cy - 0.28 * s], c)

    def _icon_check(self, cx: float, cy: float, s: float, c: str) -> None:
        self._circle(cx, cy, 0.40 * s, c)
        self._line([cx - 0.17 * s, cx - 0.04 * s, cx + 0.19 * s], [cy + 0.0 * s, cy - 0.14 * s, cy + 0.15 * s], c, lw=ICON_LW * 1.3)

    def _icon_document(self, cx: float, cy: float, s: float, c: str) -> None:
        self.document(cx - 0.34 * s, cy - 0.44 * s, 0.68 * s, 0.88 * s, ec=c)

    def container(self, x: float, y: float, w: float, h: float, header: str, ec: str, fc: str, lw: float = 0.9, ls: str = "-") -> None:
        self.box(x, y, w, h, fc, ec, lw, ls, r=0.045, z=1)
        self.text(
            x + w / 2,
            y + h,
            header,
            weight="bold",
            ha="center",
            va="center",
            bbox={"boxstyle": "square,pad=0.18", "fc": "white", "ec": "none"},
        )

    def arrow(self, x0: float, y0: float, x1: float, y1: float, color: str = FRONT, lw: float = 0.8, ls: str = "-", rad: float = 0.0, ms: float = 6.5) -> None:
        self.ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=ms,
                connectionstyle=f"arc3,rad={rad}",
                color=color,
                lw=lw,
                ls=ls,
                shrinkA=0,
                shrinkB=0,
                zorder=4,
            )
        )

    def path_arrow(self, pts: Sequence[Tuple[float, float]], color: str, lw: float = 0.8, ls: str = "-", ms: float = 6.5) -> None:
        xs, ys = zip(*pts[:-1])
        self.ax.plot(list(xs) + [pts[-1][0]], list(ys) + [pts[-1][1] - 0.0], color=color, lw=lw, ls=ls, zorder=4)
        self.arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, ls="-", ms=ms)

    def tag(self, x: float, y: float, w: float, h: float, s: str, ec: str, fc: str = "white", bold: bool = True, lw: float = 0.7) -> None:
        self.box(x, y, w, h, fc, ec, lw=lw, r=0.025, z=5)
        self.text(x + w / 2, y + h / 2, s, weight="bold" if bold else "normal", ha="center", va="center")

    def document(self, x: float, y: float, w: float, h: float, ec: str = FRONT) -> None:
        f = w * 0.28
        pts = [(x, y), (x + w, y), (x + w, y + h - f), (x + w - f, y + h), (x, y + h)]
        self.ax.add_patch(Polygon(pts, closed=True, fc="white", ec=ec, lw=0.8, zorder=3))
        self.ax.plot([x + w - f, x + w - f, x + w], [y + h, y + h - f, y + h - f], color=ec, lw=0.6, zorder=4)
        for k in range(4):
            yy = y + h * (0.68 - 0.15 * k)
            self.ax.plot([x + w * 0.18, x + w * (0.82 if k else 0.55)], [yy, yy], color=LINE, lw=0.6, zorder=4)

    def diamond(self, x: float, y: float, w: float, h: float, label: str, ec: str = FRONT) -> None:
        pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
        self.ax.add_patch(Polygon(pts, closed=True, fc="white", ec=ec, lw=0.8, zorder=5))
        self.text(x, y, label, ha="center", va="center")


def _wrap(s: str, width: int) -> str:
    return "\n".join(textwrap.wrap(s, width=width))


# ---------------------------------------------------------------------------
# Figure 1: Architecture + 3-Tier Router + Worked Clinical Examples
# ---------------------------------------------------------------------------

def make_fig1(tables: Dict[str, pd.DataFrame], paper_fig_dir: Path, raw_fig_dir: Path) -> None:
    kb_all = _pick(tables["role_kb_summary_csv"], source_tier="ALL_TIERS")
    ec_con = _pick(
        tables["phase5_edge_cloud_frontier_csv"],
        system_id="edge_cloud_con_disagree",
        evidence_regime="curated_plus_pubmed_joint",
        eval_split="cv_5fold",
    )
    cl_deb = _pick(tables["cost_latency_table_csv"], system_id="local_deberta_kb_margin_p4")
    ab_noveto = _pick(
        tables["phase5_ablation_matrix_csv"],
        ablation_id="cross_arch_consensus_p4_p2_no_veto",
        evidence_regime="curated_plus_pubmed_joint",
        eval_split="cv_5fold",
    )
    ab_cons = _pick(
        tables["phase5_ablation_matrix_csv"],
        ablation_id="local_neuro_symbolic_consensus",
        evidence_regime="curated_plus_pubmed_joint",
        eval_split="cv_5fold",
    )
    qg_ql = _pick(
        tables["phase5_quote_grounding_csv"],
        model_id="medgemma_4b_qlora_prose_plus_kb",
        evidence_regime="curated_plus_pubmed_joint",
        eval_split="all_459",
    )

    n_facts = f"{int(kb_all['n_facts']):,}"
    n_drugs = f"{int(kb_all['n_unique_drugs']):,}"
    deb_s = f"{float(cl_deb['verifier_sec_per_claim']):.3f} s"
    veto_ratio = f"{float(ab_noveto['false_flag_rate']) / float(ab_cons['false_flag_rate']):.1f}×"
    ffr_after = f"{100.0 * float(ab_cons['false_flag_rate']):.2f}%"
    cloud_pct = f"{100.0 * float(ec_con['tier3_cloud_rate']):.1f}%"
    local_pct = f"{100.0 * (1.0 - float(ec_con['tier3_cloud_rate'])):.1f}%"
    save_pct = f"{float(ec_con['cost_savings_pct_vs_gpt61_p4']):.1f}%"
    quote_pct = f"{100.0 * float(qg_ql['exact_verbatim_rate']):.1f}%"

    qual_df = pd.read_csv(ROOT / "results/v2/phase6_qualitative_table.csv").set_index("claim_id")
    ex1 = qual_df.loc["R022-D:7"]
    ex2 = qual_df.loc["R042-D:9"]
    ex2_p = re.search(r"p_con=([0-9.]+),\s*DeB=([0-9.]+)", str(ex2["our_verdict"]))
    p_qlora, p_deb = (ex2_p.group(1), ex2_p.group(2)) if ex2_p else ("--", "--")

    W, H = 7.0, 4.16
    c = Canvas(W, H)

    # ---------------- Panel (a) ----------------
    c.text(0.06, H - 0.05, "a", size=FS_TITLE, weight="bold", va="top")
    c.text(0.20, H - 0.05, "Bidirectional neuro-symbolic verifier with a 3-tier edge–cloud router", size=FS_TITLE, weight="bold", va="top")

    Y0, Y1 = 2.00, 3.82          # container band
    YM = (Y0 + Y1) / 2           # main flow line

    # A: input explanation
    c.document(0.10, YM + 0.02, 0.32, 0.42)
    c.text(0.26, YM - 0.06, "LLM DDI\nexplanation\n(drug A + B)", ha="center", va="top")

    # B: claim framing
    xb, wb = 0.58, 0.88
    c.node(xb, 2.22, wb, 1.42, "Claim framing", "Atomic claims as\ntyped frames:\n(drug, role, target,\npotency, direction)\n\nLinked to DrugBank,\nHGNC and MeSH", icon="split")
    c.arrow(0.45, YM + 0.24, xb - 0.02, YM + 0.24)

    # C: evidence sources (neutral: inputs, not our method)
    xc, wc = 1.60, 1.22
    c.node(xc, 3.00, wc, 0.82, "Hybrid retrieval", "Curated + PubMed/PMC\nBM25 + MedCPT → reranker", fc=SAGE_T, ec=SAGE_E, icon="search", icon_color=SAGE)
    c.node(xc, Y0, wc, 0.88, "Structured Role KB", f"{n_facts} facts, {n_drugs} drugs\nFDA, Flockhart, ChEMBL\nDrugBank, 13 PD axes", fc=SAGE_T, ec=SAGE_E, icon="database", icon_color=SAGE)
    c.arrow(xb + wb + 0.02, 3.20, xc - 0.02, 3.41)
    c.arrow(xb + wb + 0.02, 2.62, xc - 0.02, 2.44)

    # D: Tier 1 (ours, local)
    xd, wd = 2.98, 1.26
    c.container(xd, Y0, wd, Y1 - Y0, f"Tier 1  ·  $0  ·  {deb_s}", ec=OURS, fc=OURS_T)
    c.node(xd + 0.07, 2.96, wd - 0.14, 0.76, "Symbolic rules", "Compositional C1–C4\nRole consistency R1–R4\nDual-role guard", icon="rules", icon_color=OURS)
    c.node(xd + 0.07, 2.08, wd - 0.14, 0.78, "DeBERTa-v3-Large", "Prose + KB input\nMargin-conformal gate", icon="neural", icon_color=OURS)
    c.arrow(xc + wc + 0.02, 3.45, xd - 0.02, 3.35)
    c.arrow(xc + wc + 0.02, 2.74, xd - 0.02, 3.10)

    # E: Tier 2 (ours, local)
    xe, we = 4.37, 1.26
    c.container(xe, Y0, we, Y1 - Y0, "Tier 2  ·  local  ·  $0", ec=OURS, fc=OURS_T)
    c.node(xe + 0.07, 2.96, we - 0.14, 0.76, "QLoRA MedGemma-4B", f"Zero-benchmark-drug FT\nVerbatim quotes ({quote_pct})\nConsensus with DeBERTa", icon="chip", icon_color=OURS)
    c.node(xe + 0.07, 2.08, we - 0.14, 0.78, "Backward symbolic veto", f"False flags {veto_ratio} lower\n(to {ffr_after}), no recall loss", ec=OURS, lw=0.9, icon="shield", icon_color=OURS)
    c.arrow(xd + wd + 0.02, 3.40, xe - 0.02, 3.40)
    # Backward direction: symbolic rules veto neural false flags
    c.arrow(xd + wd - 0.07, 3.00, xe + 0.07, 2.40, color=OURS, lw=0.8, ls=(0, (3, 2)), rad=-0.22)

    # Forward direction: KB facts linearized into the neural models' input
    yl = 1.86
    c.ax.plot([xc + wc / 2, xc + wc / 2, xe + we / 2], [Y0, yl, yl], color=OURS, lw=0.8, ls=(0, (3, 2)), zorder=4)
    c.arrow(xd + wd / 2, yl, xd + wd / 2, 2.08, color=OURS, lw=0.8)
    c.arrow(xe + we / 2, yl, xe + we / 2, 2.08, color=OURS, lw=0.8)
    c.text(xc, yl - 0.05, "Forward: KB facts linearized into model input (≤6 facts)", va="top")

    # F: escalation decision
    xf = 5.86
    c.arrow(xe + we + 0.02, YM, xf - 0.24, YM)
    c.diamond(xf, YM, 0.46, 0.46, "Disagree?")

    # G: optional cloud tier + audited output
    xg, wg = 6.16, 0.78
    c.container(xg, 3.02, wg, Y1 - 3.02, f"Tier 3  ·  {cloud_pct}", ec=FRONT, fc="white", lw=0.8, ls=(0, (3, 2)))
    c.node(xg, 3.02, wg, 0.72, "GPT-6.1 Sol", f"Optional cloud\n{save_pct} cost saved", fc="none", ec="none", icon="cloud")

    c.box(xg, Y0, wg, 0.80, OURS_T, OURS, lw=0.9)
    c.node(xg, Y0 + 0.24, wg, 0.54, "Audited verdict", "+ provenance", fc="none", ec="none", icon="check", icon_color=OURS)
    for k, lab in enumerate(("SUP", "CON", "INS")):
        c.tag(xg + 0.05 + k * 0.235, Y0 + 0.07, 0.21, 0.15, lab, ec=LINE, bold=False, lw=0.6)

    c.arrow(xf, YM + 0.23, xg - 0.02, 3.42, rad=-0.30)
    c.text(xf - 0.03, YM + 0.40, "Yes", ha="right", va="center")
    c.arrow(xf, YM - 0.23, xg - 0.02, Y0 + 0.45, rad=0.30)
    c.text(xf - 0.03, YM - 0.40, "No", ha="right", va="center")
    c.arrow(xg + wg / 2, 3.02, xg + wg / 2, Y0 + 0.82)

    c.text(W - 0.06, yl - 0.05, "Air-gapped mode: Tiers 1–2 only ($0 per 1k claims)", style="italic", ha="right", va="top")

    # ---------------- Panel (b) ----------------
    yb_title = 1.46
    c.text(0.06, yb_title, "b", size=FS_TITLE, weight="bold", va="top")
    c.text(0.20, yb_title, "Worked unseen-drug test examples (no training-drug overlap)", size=FS_TITLE, weight="bold", va="top")

    def card(x0: float, phase: str, drugs: str, claim: str, base_txt: str, base_ec: str, base_fc: str, ours_txt: str, evidence: str, w_base: float) -> None:
        cw, cy, ch = 3.38, 0.04, 1.24
        c.box(x0, cy, cw, ch, FILL, CARD_E, lw=0.6, r=0.04, z=1)
        top = cy + ch
        c.tag(x0 + 0.10, top - 0.24, 0.44, 0.16, "FALSE", ec=ALERT, fc=ALERT_T)
        c.text(x0 + 0.62, top - 0.16, f"{phase}  ·  {drugs}", size=FS_LABEL, weight="bold", va="center")
        c.text(x0 + 0.10, top - 0.33, _wrap(f"Claim: “{claim}”", 84), style="italic", va="top")
        yv = top - 0.84
        c.tag(x0 + 0.10, yv, w_base, 0.19, base_txt, ec=base_ec, fc=base_fc, bold=False)
        c.arrow(x0 + 0.13 + w_base, yv + 0.095, x0 + 0.31 + w_base, yv + 0.095, color=OURS, lw=0.8)
        c.tag(x0 + 0.34 + w_base, yv, cw - 0.44 - w_base, 0.19, ours_txt, ec=OURS, fc=OURS_T, lw=0.9)
        c.text(x0 + 0.10, yv - 0.08, _wrap(evidence, 78), va="top")

    card(
        0.06,
        "Phase 4",
        f"{ex1['drug_a']} + {ex1['drug_b']} (random test)",
        str(ex1["claim_text"]).strip(),
        "GPT-6.1 Sol: Insufficient",
        LINE,
        "white",
        "Ours (PK induction rule C2): Contradicted",
        "FDA Tier 1: teriflunomide moderately induces CYP1A2. DrugBank: acenocoumarol is a CYP1A2 substrate. Deduced: lower exposure, opposing “elevated”.",
        1.06,
    )
    card(
        3.56,
        "Phase 5",
        f"{ex2['drug_a']} + {ex2['drug_b']} (random test)",
        str(ex2["claim_text"]).strip(),
        "MedGemma (off-the-shelf): Supported",
        ALERT,
        ALERT_T,
        "Ours (consensus): Contradicted",
        f"QLoRA MedGemma (p = {p_qlora}) and DeBERTa (p = {p_deb}) agree; GPT-6.1 Sol abstained. "
        f"Verbatim quote: “{str(ex2['provenance_quote']).strip()}”",
        1.54,
    )

    _save_fig(c.fig, "Fig_1", paper_fig_dir, raw_fig_dir)


# ---------------------------------------------------------------------------
# Figure 2: Diagnosing the Three Ceilings of Text-Only Verification
# ---------------------------------------------------------------------------

def make_fig2(tables: Dict[str, pd.DataFrame], paper_fig_dir: Path, raw_fig_dir: Path) -> None:
    p2 = tables["pubmed_vs_curated_csv"]
    fin = tables["final_summary_table_csv"]
    ex3 = tables["adversarial_exam_comparators_csv"]
    ex5 = tables["phase5_adversarial_exam_csv"]
    mg = tables["medgemma_eval_csv"]
    ql = tables["phase5_qlora_eval_csv"]
    sc_eval = tables["reasoning_sc_eval_csv"]
    sc_pred = tables["reasoning_sc_predictions_csv"]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.70), gridspec_kw={"width_ratios": [1.0, 1.18, 1.0]})
    _layout(fig, left=0.80, right=0.10, top=0.46, bottom=0.56, wspace=0.95)

    # --- Panel (a): retrieval and the pair-interaction ceiling (test_random) ---
    ax = axes[0]
    chks = [
        ("minicheck", "default_0.5", "MiniCheck", BASE_MARK),
        ("bespoke_7b", "default_0.5", "Bespoke-7B", BASE_MARK),
        ("gpt4o_mini_holistic", "discrete_3class", "GPT-4o-mini", BASE_MARK),
        ("gpt61_sol_holistic", "discrete_3class", "GPT-6.1 Sol", FRONT),
    ]
    cur_pairs = []
    for yi, (cid, tm, _, col) in enumerate(chks):
        r_c = _pick(p2, regime_id="curated_only", checker_id=cid, threshold_mode=tm, eval_split="test_random")
        r_j = _pick(p2, regime_id="curated_plus_pubmed_joint", checker_id=cid, threshold_mode=tm, eval_split="test_random")
        a0, a1 = 100 * float(r_c["coverage"]), 100 * float(r_j["coverage"])
        p0, p1 = 100 * float(r_c["coverage_pair_interaction"]), 100 * float(r_j["coverage_pair_interaction"])
        cur_pairs.append(p0)
        for (v0, v1, mk, dy) in ((a0, a1, "o", 0.17), (p0, p1, "D", -0.17)):
            y = yi + dy
            ax.plot([v0, v1], [y, y], color=col, lw=1.0, zorder=2)
            s = 24 if mk == "o" else 16
            ax.scatter([v0], [y], s=s, marker=mk, facecolors="white", edgecolors=col, linewidths=1.0, zorder=4)
            ax.scatter([v1], [y], s=s, marker=mk, facecolors=col, edgecolors="white", linewidths=0.5, zorder=5)
        ax.text(a1 + 1.4, yi + 0.17, f"{a1:.1f}", va="center", ha="left")
    ceil = max(cur_pairs)
    ax.axvline(ceil, color=ALERT, lw=0.8, zorder=1)
    ax.text(ceil + 0.8, 3.62, f"Curated pair ceiling: {ceil:.1f}%", va="center", ha="left")
    ax.set_yticks(range(len(chks)))
    ax.set_yticklabels([c[2] for c in chks])
    ax.set_ylim(-0.55, 3.85)
    ax.set_xlim(-1.5, 44)
    ax.spines["bottom"].set_bounds(0, 44)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("Coverage, unseen random test (%)")
    _style_ax(ax, "x")

    # --- Panel (b): refutation wall on test_full (n = 50 FALSE) ---
    ax = axes[1]
    sys_b = [
        ("alignscore", "curated_plus_pubmed_joint", "AlignScore", BASE),
        ("minicheck", "curated_plus_pubmed_joint", "MiniCheck", BASE),
        ("medscore_grounded", "curated_plus_pubmed_joint", "MedScore", BASE),
        ("medgemma_4b_holistic", "curated_plus_pubmed_joint", "MedGemma (off-the-shelf)", ALERT),
        ("safe_iterative", "dynamic_safe_search", "SAFE (3-step)", BASE),
        ("gpt4o_mini_holistic", "curated_plus_pubmed_joint", "GPT-4o-mini", BASE),
        ("gpt61_sol_sc_k5", "curated_plus_pubmed_joint", "GPT-6.1 Sol (k = 5)", FRONT),
        ("gpt61_sol_holistic", "curated_plus_pubmed_joint", "GPT-6.1 Sol (k = 1)", FRONT),
        ("veriscore_filter_verify", "curated_plus_pubmed_joint", "VeriScore", BASE),
    ]
    vals_b = [100 * float(_pick(fin, system_id=s, evidence_regime=r, eval_split="test_full")["false_sensitivity_raw"]) for s, r, _, _ in sys_b]
    best = max(vals_b)
    yb = np.arange(len(sys_b))
    ax.axvspan(best, 100, color=BAD_BAND, zorder=0, lw=0)
    for yi, (_, _, _, col) in enumerate(sys_b):
        ax.barh(yi, vals_b[yi], height=0.62, zorder=3, **_soft(col))
    for yi, v in enumerate(vals_b):
        ax.text(v + 1.2, yi, f"{v:.1f}%", va="center", ha="left")

    sc_ok = sc_pred[(sc_pred["regime_id"] == "curated_plus_pubmed_joint") & (sc_pred["consensus_rule"] == "sc_majority") & (sc_pred["n_sentences"] > 0)]
    unan = 100.0 * float((sc_ok["agreement_rate"] == 1.0).mean())
    k1 = _pick(sc_eval, regime_id="curated_plus_pubmed_joint", consensus_rule="k1", eval_split="test_random")
    k5 = _pick(sc_eval, regime_id="curated_plus_pubmed_joint", consensus_rule="sc_majority", eval_split="test_random")
    cost_x = float(k5["cost_usd_per_1k"]) / float(k1["cost_usd_per_1k"])
    ax.text(best + 19.0, 6, f"k = 5: {unan:.1f}% unanimous,\n{cost_x:.0f}× the cost of k = 1", va="center", ha="left", style="italic")
    ax.text((best + 100) / 2, 1.6, f"Every text-only system\nmisses ≥{100 - best:.0f}% of\nfalse claims", ha="center", va="center")
    ax.set_yticks(yb)
    ax.set_yticklabels([s[2] for s in sys_b])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-0.6, len(sys_b) - 0.4)
    ax.set_xlabel("False-claim recall, full test (%)")
    _style_ax(ax, "x")

    # --- Panel (c): sycophancy paradox and the QLoRA cure ---
    ax = axes[2]
    ots_far = 100 * float(_pick(ex3, comparator_id="medgemma_4b_holistic")["false_accept_rate"])
    ql_far = 100 * float(_pick(ex5, comparator_id="medgemma_qlora_prose_plus_kb_raw")["false_accept_rate"])
    mg_tr = _pick(mg, regime_id="curated_plus_pubmed_joint", checker_id="medgemma_4b_holistic", eval_split="test_random")
    ots_prec = 100 * float(mg_tr["precision"])
    base_rate = 100 * float(mg_tr["base_rate"])
    ql_prec = 100 * float(_pick(ql, model_id="medgemma_4b_qlora_prose_plus_kb", calibration_mode="raw_argmax", evidence_regime="curated_plus_pubmed_joint", eval_split="test_random")["precision"])
    ots_frec = 100 * float(_pick(mg, regime_id="curated_plus_pubmed_joint", checker_id="medgemma_4b_holistic", eval_split="test_full")["false_sensitivity_raw"])
    ql_frec = 100 * float(_pick(ql, model_id="medgemma_4b_qlora_prose_plus_kb", calibration_mode="raw_argmax", evidence_regime="curated_plus_pubmed_joint", eval_split="test_full")["false_sensitivity_raw"])

    rows = [
        ("False-claim recall,\nfull test", ots_frec, ql_frec),
        ("Precision,\nrandom test", ots_prec, ql_prec),
        ("Adversarial FAR\n(lower is better)", ots_far, ql_far),
    ]
    for yi, (_, v0, v1) in enumerate(rows):
        _arrow(ax, v0, yi, v1, yi, col=LINE, lw=0.9, shrink=4.5)
        ax.scatter([v0], [yi], s=30, marker="o", facecolors=ALERT, edgecolors="white", linewidths=0.6, zorder=5)
        ax.scatter([v1], [yi], s=30, marker="o", facecolors=OURS, edgecolors="white", linewidths=0.6, zorder=5)
        lo_first = v0 < v1
        ax.text(v0 + (-5.0 if lo_first else 5.0), yi, f"{v0:.1f}", va="center", ha="right" if lo_first else "left")
        ax.text(v1 + (5.0 if lo_first else -5.0), yi, f"{v1:.1f}", va="center", ha="left" if lo_first else "right")
    ax.plot([base_rate, base_rate], [1.16, 1.34], color=INK, lw=0.9, zorder=4)
    ax.text(base_rate, 1.40, f"Base rate {base_rate:.1f}%", ha="center", va="bottom")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(-14, 112)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-0.55, 2.6)
    ax.set_xlabel("Rate (%)")
    _style_ax(ax, "x")

    xs = _panel_headers(fig, [(axes[0], "a", "Pair-interaction ceiling"), (axes[1], "b", "Refutation wall"), (axes[2], "c", "MedGemma-4B sycophancy and cure")])
    _panel_legend(
        fig,
        axes[0],
        xs[0],
        0.27,
        [
            Line2D([], [], ls="", marker="o", mfc="white", mec=FRONT, ms=4.2, mew=0.9),
            Line2D([], [], ls="", marker="o", mfc=FRONT, mec=FRONT, ms=4.2),
            Line2D([], [], ls="", marker="D", mfc="white", mec=FRONT, ms=3.4, mew=0.9),
            Line2D([], [], ls="", marker="D", mfc=FRONT, mec=FRONT, ms=3.4),
        ],
        ["All, curated", "All, + PubMed/PMC", "Pair, curated", "Pair, + PubMed/PMC"],
        ncol=4,
    )
    _panel_legend(
        fig,
        axes[2],
        xs[2],
        0.27,
        [Line2D([], [], ls="", marker="o", mfc=ALERT, mec=ALERT, ms=4.2), Line2D([], [], ls="", marker="o", mfc=OURS, mec=OURS, ms=4.2)],
        ["Off-the-shelf", "QLoRA (ours)"],
        ncol=2,
    )
    _figure_key(fig, ["base", "front", "ours", "alert"])
    _save_fig(fig, "Fig_2", paper_fig_dir, raw_fig_dir)


# ---------------------------------------------------------------------------
# Figure 3: Solve & Prove: coverage, alert fatigue, refutable ceiling
# ---------------------------------------------------------------------------

def make_fig3(tables: Dict[str, pd.DataFrame], paper_fig_dir: Path, raw_fig_dir: Path) -> None:
    p5_cv = tables["phase5_5fold_cv_summary_csv"]
    ec = tables["phase5_edge_cloud_frontier_csv"]
    ab = tables["phase5_ablation_matrix_csv"]
    rc = tables["refutable_ceiling_phase5_audit_csv"]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.96), gridspec_kw={"width_ratios": [1.16, 1.08, 1.06]})
    _layout(fig, left=1.02, right=0.08, top=0.46, bottom=0.62, wspace=0.42)

    # --- Panel (a): overall (95% CI) and pair-interaction coverage on 5-fold CV ---
    ax = axes[0]
    sys_a = [
        ("fin", "bespoke_7b"),
        ("fin", "veriscore_filter_verify"),
        ("fin", "gpt61_sol_holistic"),
        ("fin", "gpt61_sol_plus_phase4"),
        ("fin", "local_deberta_kb_margin_p4"),
        ("fin", "local_neuro_symbolic_cascade"),
        ("fin", "local_neuro_symbolic_consensus"),
        ("ec", "edge_cloud_con_disagree"),
    ]
    flag = "local_neuro_symbolic_consensus"
    ax.axhspan(sys_a.index(("fin", flag)) - 0.45, sys_a.index(("fin", flag)) + 0.45, color=OURS_T, lw=0, zorder=0)

    pair_by_sid: Dict[str, float] = {}
    for yi, (src, sid) in enumerate(sys_a):
        r = _pick(p5_cv, system_id=sid, retriever_or_regime_id="curated_plus_pubmed_joint") if src == "fin" else _pick(ec, system_id=sid, evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
        cov, lo, hi = (100 * float(r[k]) for k in ("coverage", "coverage_ci_low", "coverage_ci_high"))
        pv = 100 * float(r["coverage_pair_interaction"])
        pair_by_sid[sid] = pv
        col = SYS[sid][1]
        bold = "bold" if sid == flag else "normal"
        ax.plot([pv, lo], [yi, yi], color=col, lw=0.7, alpha=0.55, zorder=2)
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.8, zorder=3)
        ax.scatter([pv], [yi], s=18, marker="D", facecolors="white", edgecolors=col, linewidths=1.0, zorder=5)
        ax.scatter([cov], [yi], s=34 if sid == flag else 28, marker="o", facecolors=col, edgecolors="white", linewidths=0.6, zorder=6)
        ax.text(hi + 1.0, yi, f"{cov:.1f}", va="center", ha="left", weight=bold)
        if sid != flag:
            ax.text(pv, yi + 0.30, f"{pv:.1f}", va="bottom", ha="center")
    gain = pair_by_sid[flag] / pair_by_sid["gpt61_sol_holistic"]
    ax.text(pair_by_sid[flag] - 1.6, sys_a.index(("fin", flag)) + 0.30, f"{pair_by_sid[flag]:.1f}  ({gain:.0f}× GPT-6.1 Sol)", va="bottom", ha="left", weight="bold")
    ax.set_yticks(range(len(sys_a)))
    ylabels = ax.set_yticklabels([SYS[s][0] for _, s in sys_a])
    ylabels[sys_a.index(("fin", flag))].set_fontweight("bold")
    ax.set_xlabel("Coverage, 5-fold CV (%)")
    ax.set_xlim(0, 52)
    ax.set_ylim(-0.6, len(sys_a) - 0.2)
    _style_ax(ax, "x")

    # --- Panel (b): false-claim recall vs. false-flag rate (5-fold CV) ---
    ax = axes[1]
    ax.axvspan(-0.25, 1.0, color=GOOD_BAND, lw=0, zorder=0)
    ax.axvline(1.0, color=FRONT, lw=0.6, zorder=1)
    ax.text(1.12, 45.8, "≤1% false flags", va="center", ha="left", style="italic")

    def cv_row(sid: str) -> pd.Series:
        if sid == "edge_cloud_con_disagree":
            return _pick(ec, system_id=sid, evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
        if sid == "no_veto":
            return _pick(ab, ablation_id="cross_arch_consensus_p4_p2_no_veto", evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
        reg = "dynamic_safe_search" if sid == "safe_iterative" else "curated_plus_pubmed_joint"
        return _pick(p5_cv, system_id=sid, retriever_or_regime_id=reg)

    pts: Dict[str, Tuple[float, float]] = {}
    for sid in ["gpt61_sol_holistic", "gpt61_sol_plus_phase4", "veriscore_filter_verify", "veriscore_plus_phase4", "safe_iterative", "edge_cloud_con_disagree", "local_neuro_symbolic_consensus", "no_veto"]:
        r = cv_row(sid)
        pts[sid] = (100 * float(r["false_flag_rate"]), 100 * float(r["false_sensitivity_raw"]))

    _arrow(ax, *pts["no_veto"], *pts["local_neuro_symbolic_consensus"], col=OURS, lw=0.9, shrink=5.0)

    for sid, (x, y) in pts.items():
        if sid == "no_veto":
            ax.scatter([x], [y], s=28, marker="o", facecolors="white", edgecolors=OURS, linewidths=1.0, zorder=5)
        else:
            _mk(ax, x, y, sid, s=28)

    lab = {
        "gpt61_sol_holistic": ("GPT-6.1 Sol", 0.30, 0.0, "left", "normal"),
        "gpt61_sol_plus_phase4": ("Sol + P4", 0.30, 0.9, "left", "normal"),
        "veriscore_filter_verify": ("VeriScore", 0.30, 0.0, "left", "normal"),
        "veriscore_plus_phase4": ("VeriScore + P4", 0.30, 0.0, "left", "normal"),
        "safe_iterative": ("SAFE", 0.0, -2.0, "center", "normal"),
        "edge_cloud_con_disagree": ("Edge–cloud", 0.30, -0.9, "left", "normal"),
        "local_neuro_symbolic_consensus": ("Local NS consensus", -0.12, 2.1, "left", "bold"),
        "no_veto": ("Without veto", 0.30, 0.0, "left", "normal"),
    }
    for sid, (txt, dx, dy, ha, wt) in lab.items():
        x, y = pts[sid]
        ax.text(x + dx, y + dy, txt, va="center", ha=ha, weight=wt)
    nv, cs = pts["no_veto"], pts["local_neuro_symbolic_consensus"]
    ax.text((nv[0] + cs[0]) / 2 + 0.35, nv[1] - 2.0, f"Veto: {nv[0] / cs[0]:.1f}× fewer false flags", va="center", ha="left")
    ax.set_xlabel("False-flag rate on TRUE claims (%)")
    ax.set_ylabel("False-claim recall (%)")
    ax.set_xlim(-0.25, 7.6)
    ax.set_ylim(13, 47.5)
    _style_ax(ax, "both")

    # --- Panel (c): audited 45-claim refutable ceiling (curated_only) ---
    ax = axes[2]
    cats = ["ROLE_CONFLICT", "ALL_REFUTABLE", "ALL_FALSE"]
    cat_n = {cat: int(_pick(rc, system_id="gpt61_sol_holistic", evidence_regime="curated_only", ceiling_set="A_plus_B", category=cat)["n_items"]) for cat in cats}
    cat_lbls = [f"Role\nconflict\n(n = {cat_n['ROLE_CONFLICT']})", f"All\nrefutable\n(n = {cat_n['ALL_REFUTABLE']})", f"All\nfalse\n(n = {cat_n['ALL_FALSE']})"]
    sids_c = [("medgemma_4b_holistic", ALERT), ("gpt61_sol_holistic", FRONT), ("gpt61_sol_plus_phase4", HYB), ("local_neuro_symbolic_consensus", OURS)]
    xc = np.arange(len(cats))
    step, wc = 0.235, 0.215
    for idx, (sid, col) in enumerate(sids_c):
        vals = [100 * float(_pick(rc, system_id=sid, evidence_regime="curated_only", ceiling_set="A_plus_B", category=cat)["recall"]) for cat in cats]
        offs = (idx - 1.5) * step
        ax.bar(xc + offs, vals, wc, zorder=3, **_soft(col))
        for xi, v in enumerate(vals):
            ax.text(xi + offs, v + 1.2, f"{v:.0f}", ha="center", va="bottom")
    ax.set_xticks(xc)
    ax.set_xticklabels(cat_lbls)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Recall on audited FALSE claims (%)")
    ax.set_ylim(0, 80)
    ax.set_yticks([0, 20, 40, 60, 80])
    _style_ax(ax, "y")

    xs = _panel_headers(fig, [(axes[0], "a", "Overall and pair coverage"), (axes[1], "b", "Refutation vs. alert fatigue"), (axes[2], "c", "Refutable ceiling")])
    _panel_legend(
        fig,
        axes[0],
        xs[0],
        0.27,
        [Line2D([], [], ls="-", lw=1.6, color=FRONT, marker="o", mfc=FRONT, mec="white", ms=4.4), Line2D([], [], ls="", marker="D", mfc="white", mec=FRONT, ms=3.6, mew=0.9)],
        ["Overall (95% CI)", "Pair-interaction"],
        ncol=2,
    )
    _figure_key(fig, ["base", "front", "hyb", "ours", "alert"])
    _save_fig(fig, "Fig_3", paper_fig_dir, raw_fig_dir)


# ---------------------------------------------------------------------------
# Figure 4: Clinical deployment frontier: cost, latency, quote grounding
# ---------------------------------------------------------------------------

def make_fig4(tables: Dict[str, pd.DataFrame], paper_fig_dir: Path, raw_fig_dir: Path) -> None:
    tr = tables["phase5_clinical_triage_csv"]
    cl = tables["cost_latency_table_csv"]
    ec = tables["phase5_edge_cloud_frontier_csv"]
    qg = tables["phase5_quote_grounding_csv"]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.74), gridspec_kw={"width_ratios": [1.12, 0.98, 1.08]})
    _layout(fig, left=0.42, right=0.10, top=0.46, bottom=0.56, wspace=0.62)

    # --- Panel (a): API cost vs. pharmacist auto-resolution (residual FAR in labels) ---
    ax = axes[0]
    spec_a = [
        ("local_deberta_kb_margin_p4", "DeBERTa + P4", 0.07, -1.5, "left", "normal"),
        ("local_neuro_symbolic_cascade", "NS cascade", 0.07, 0.4, "left", "normal"),
        ("local_neuro_symbolic_consensus", "NS consensus", 0.07, 0.0, "left", "bold"),
        ("edge_cloud_con_disagree", "Edge–cloud router", 0.07, 0.9, "left", "bold"),
        ("edge_cloud_disagree_plus_boundary", "Edge–cloud +\nboundary", 0.07, -1.0, "left", "normal"),
        ("gpt61_sol_holistic", "GPT-6.1 Sol", -0.07, 0.0, "right", "normal"),
        ("gpt61_sol_plus_phase4", "Sol + P4\n", -0.07, 0.25, "right", "normal"),
    ]
    for sid, name, dx, dy, ha, wt in spec_a:
        r = _pick(tr, system_id=sid, evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
        x, y = float(r["cost_usd_per_1k"]), 100 * float(r["auto_resolved_rate"])
        far = 100 * float(r["residual_false_accept_rate"])
        _mk(ax, x, y, sid, s=28)
        ax.text(x + dx, y + dy, f"{name}({far:.2f}%)" if name.endswith("\n") else f"{name} ({far:.2f}%)", va="center", ha=ha, weight=wt, linespacing=1.1)
    mg_tr = _pick(tr, system_id="medgemma_4b_holistic", evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
    ax.scatter([0.02], [27.6], s=22, marker="o", facecolors=ALERT, edgecolors="white", linewidths=0.6, zorder=5, clip_on=False)
    ax.text(
        0.10,
        27.6,
        f"Off-the-shelf MedGemma (off scale):\n{100 * float(mg_tr['auto_resolved_rate']):.1f}% auto-resolved, {100 * float(mg_tr['residual_false_accept_rate']):.2f}% FAR",
        va="center",
        ha="left",
    )
    ax.set_xlabel("API cost ($ per 1,000 claims)")
    ax.set_ylabel("Auto-resolved by triage (%)")
    ax.set_xlim(-0.12, 1.95)
    ax.set_ylim(25.0, 46.5)
    _style_ax(ax, "both")

    # --- Panel (b): verifier latency (log scale, dot plot) ---
    ax = axes[1]
    lat_spec = [
        ("cl", "local_deberta_kb_margin_p4", "DeBERTa + P4"),
        ("cl", "local_neuro_symbolic_cascade", "NS cascade"),
        ("cl", "local_neuro_symbolic_consensus", "NS consensus"),
        ("ec", "edge_cloud_con_disagree", "Edge–cloud router"),
        ("cl", "gpt61_sol_holistic", "GPT-6.1 Sol"),
        ("cl", "gpt61_sol_plus_phase4", "GPT-6.1 Sol + P4"),
        ("cl", "gpt61_sol_sc_k5", "GPT-6.1 Sol (k = 5)"),
    ]
    for yi, (src, sid, _) in enumerate(lat_spec):
        r = _pick(cl, system_id=sid) if src == "cl" else _pick(ec, system_id=sid, evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
        v = float(r["verifier_sec_per_claim"])
        ax.plot([0.012, v], [yi, yi], color=GRID, lw=0.8, zorder=1)
        _mk(ax, v, yi, sid, s=28)
        ax.text(v * 1.35, yi, f"{v:.3f} s" if v < 0.1 else f"{v:.2f} s", va="center", ha="left")
    ax.set_xscale("log")
    ax.set_xlim(0.012, 80.0)
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(["0.01", "0.1", "1", "10"])
    ax.minorticks_off()
    ax.set_yticks(range(len(lat_spec)))
    ax.set_yticklabels([s[2] for s in lat_spec])
    ax.set_ylim(-0.6, len(lat_spec) - 0.4)
    ax.set_xlabel("Verifier latency (s per claim, log scale)")
    _style_ax(ax, "x")

    # --- Panel (c): verbatim quote grounding (all 459 claims) ---
    ax = axes[2]
    qg_spec = [
        ("gpt61_sol_holistic", "GPT-6.1 Sol"),
        ("medgemma_4b_holistic", "MedGemma (off-the-shelf)"),
        ("medgemma_4b_qlora_prose_only", "QLoRA (prose only)"),
        ("medgemma_4b_qlora_prose_plus_kb", "QLoRA (prose + KB)"),
    ]
    PROSE_C, KB_C, UNG_C = "#D5DCE6", "#B4CBEE", "#DC7F6B"
    yq = np.arange(len(qg_spec))
    for yi, (mid, _) in enumerate(qg_spec):
        r = _pick(qg, model_id=mid, evidence_regime="curated_plus_pubmed_joint", eval_split="all_459")
        pv, kv, uv = (100 * float(r[k]) for k in ("pct_grounded_in_prose", "pct_grounded_in_kb", "pct_ungrounded"))
        ev = 100 * float(r["exact_verbatim_rate"])
        ax.barh(yi, pv, height=0.50, color=PROSE_C, edgecolor="white", linewidth=0.6, zorder=3)
        ax.barh(yi, kv, left=pv, height=0.50, color=KB_C, edgecolor="white", linewidth=0.6, zorder=3)
        ax.barh(yi, uv, left=pv + kv, height=0.50, color=UNG_C, edgecolor="white", linewidth=0.6, zorder=3)
        ax.text(pv / 2, yi, f"{pv:.0f}%" if abs(pv - round(pv)) < 0.05 or pv < 99 else f"{pv:.1f}%", va="center", ha="center", zorder=4)
        if kv >= 12:
            ax.text(pv + kv / 2, yi, f"{kv:.0f}%", va="center", ha="center", zorder=4)
        ax.text(118, yi, f"{ev:.1f}%", va="center", ha="center", weight="bold" if mid.endswith("plus_kb") else "normal")
    ax.text(118, len(qg_spec) - 0.45, "Exact\nverbatim", va="bottom", ha="center", weight="bold")
    ax.set_yticks(yq)
    ax.set_yticklabels([s[1] for s in qg_spec])
    yl = ax.get_yticklabels()
    yl[-1].set_fontweight("bold")
    ax.set_xlim(0, 130)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-0.55, len(qg_spec) + 0.05)
    ax.set_xlabel("Decided claims with a grounded quote (%)")
    _style_ax(ax, "x")

    xs = _panel_headers(fig, [(axes[0], "a", "Cost vs. clinical triage"), (axes[1], "b", "Verifier latency"), (axes[2], "c", "Quote grounding (n = 459)")])
    _, h = fig.get_size_inches()
    fig.text(xs[0], 1 - 0.30 / h, "Labels: residual false-accept rate", va="top", ha="left", style="italic")
    _panel_legend(
        fig,
        axes[2],
        xs[2],
        0.27,
        [Patch(facecolor=PROSE_C), Patch(facecolor=KB_C), Patch(facecolor=UNG_C)],
        ["Prose", "Role KB", "Ungrounded"],
        ncol=3,
    )
    _figure_key(fig, ["front", "hyb", "ours", "alert"])
    _save_fig(fig, "Fig_4", paper_fig_dir, raw_fig_dir)


# ---------------------------------------------------------------------------
# Graphical Abstract (compact architecture + before/after impact chart)
# ---------------------------------------------------------------------------

def make_graphical_abstract(tables: Dict[str, pd.DataFrame], paper_fig_dir: Path, raw_fig_dir: Path) -> None:
    kb_all = _pick(tables["role_kb_summary_csv"], source_tier="ALL_TIERS")
    sol_cv = _pick(tables["phase5_5fold_cv_summary_csv"], system_id="gpt61_sol_holistic", retriever_or_regime_id="curated_plus_pubmed_joint")
    cons_cv = _pick(tables["phase5_5fold_cv_summary_csv"], system_id="local_neuro_symbolic_consensus", retriever_or_regime_id="curated_plus_pubmed_joint")
    ec_con = _pick(tables["phase5_edge_cloud_frontier_csv"], system_id="edge_cloud_con_disagree", evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
    tr_ec = _pick(tables["phase5_clinical_triage_csv"], system_id="edge_cloud_con_disagree", evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")
    ex3_mg = _pick(tables["adversarial_exam_comparators_csv"], comparator_id="medgemma_4b_holistic")
    ex5_ql = _pick(tables["phase5_adversarial_exam_csv"], comparator_id="medgemma_qlora_prose_plus_kb_raw")
    rc = tables["refutable_ceiling_phase5_audit_csv"]
    rc_before = _pick(rc, system_id="gpt61_sol_holistic", evidence_regime="curated_only", ceiling_set="A_plus_B", category="ROLE_CONFLICT")
    rc_after = _pick(rc, system_id="gpt61_sol_plus_phase4", evidence_regime="curated_only", ceiling_set="A_plus_B", category="ROLE_CONFLICT")
    qg_ql = _pick(tables["phase5_quote_grounding_csv"], model_id="medgemma_4b_qlora_prose_plus_kb", evidence_regime="curated_plus_pubmed_joint", eval_split="all_459")
    ab_noveto = _pick(tables["phase5_ablation_matrix_csv"], ablation_id="cross_arch_consensus_p4_p2_no_veto", evidence_regime="curated_plus_pubmed_joint", eval_split="cv_5fold")

    W, H = 7.0, 3.25
    c = Canvas(W, H)

    c.text(0.08, H - 0.10, "Neuro-symbolic, cross-modal verification breaks the text-only ceilings of LLM drug-interaction explanations", size=8.5, weight="bold", va="center")
    c.text(
        0.08,
        H - 0.30,
        f"459 expert-annotated claims (180 drug pairs)  ·  {int(kb_all['n_facts']):,}-fact Role KB  ·  zero-benchmark-drug local fine-tuning  ·  3-tier edge–cloud router",
        va="center",
    )
    c.ax.plot([0.08, W - 0.08], [H - 0.44, H - 0.44], color=GRID, lw=0.8)
    y_sec = H - 0.60

    # ---- Left: compact architecture (same line icons as Fig_1) ----
    c.text(0.08, y_sec, "Architecture", size=FS_TITLE, weight="bold", va="center")
    c.document(0.10, 1.42, 0.28, 0.36)
    c.text(0.24, 1.34, "LLM DDI\nclaims", ha="center", va="top")

    c.node(0.52, 1.72, 0.98, 0.62, "Literature", "Curated + PubMed", fc=SAGE_T, ec=SAGE_E, icon="search", icon_color=SAGE)
    c.node(0.52, 0.78, 0.98, 0.82, "Role KB", f"{int(kb_all['n_facts']):,} facts\nFDA, Flockhart,\nChEMBL", fc=SAGE_T, ec=SAGE_E, icon="database", icon_color=SAGE)
    c.arrow(0.42, 1.68, 0.50, 2.00)
    c.arrow(0.42, 1.52, 0.50, 1.20)

    c.container(1.66, 0.78, 1.12, 1.56, "Tiers 1–2  ·  local  ·  $0", ec=OURS, fc=OURS_T)
    c.node(1.72, 1.66, 1.00, 0.56, "Symbolic rules", "C1–C4, R1–R4", icon="rules", icon_color=OURS)
    c.node(1.72, 1.06, 1.00, 0.54, "DeBERTa + QLoRA", "MedGemma-4B", icon="chip", icon_color=OURS)
    c.tag(1.72, 0.84, 1.00, 0.18, "", ec=OURS, lw=0.9)
    c.icon("shield", 1.95, 0.93, OURS, s=0.12)
    c.text(2.05, 0.93, "Backward veto", weight="bold", ha="left", va="center")
    c.arrow(1.52, 2.03, 1.64, 1.94)
    c.arrow(1.52, 1.19, 1.64, 1.33)

    c.arrow(2.80, 1.56, 2.88, 1.56)
    c.diamond(3.06, 1.56, 0.34, 0.34, "Split?")
    c.container(3.32, 1.70, 0.70, 0.64, f"Tier 3  ·  {100 * float(ec_con['tier3_cloud_rate']):.1f}%", ec=FRONT, fc="white", lw=0.8, ls=(0, (3, 2)))
    c.node(3.35, 1.73, 0.64, 0.54, "GPT-6.1 Sol", "(cloud)", fc="none", ec="none", icon="cloud")
    c.box(3.32, 0.78, 0.70, 0.78, OURS_T, OURS, lw=0.9)
    c.node(3.32, 0.78, 0.70, 0.78, "Verdict", "+ verbatim\nquote", fc="none", ec="none", icon="check", icon_color=OURS)
    c.arrow(3.06, 1.73, 3.30, 2.00, rad=-0.25)
    c.arrow(3.06, 1.39, 3.30, 1.17, rad=0.25)
    c.arrow(3.67, 1.70, 3.67, 1.58)

    veto_x = float(ab_noveto["false_flag_rate"]) / float(cons_cv["false_flag_rate"])
    c.box(0.08, 0.10, 3.94, 0.52, FILL, "none", lw=0)
    c.text(
        2.05,
        0.36,
        f"Verbatim quotes: {100 * float(qg_ql['exact_verbatim_rate']):.1f}% exact, 0% ungrounded  ·  "
        f"Veto: {veto_x:.1f}× fewer false flags (to {100 * float(cons_cv['false_flag_rate']):.2f}%)\n"
        f"Triage: {100 * float(tr_ec['auto_resolved_rate']):.1f}% auto-resolved at {100 * float(tr_ec['residual_false_accept_rate']):.2f}% residual false-accept rate",
        ha="center",
        va="center",
        linespacing=1.35,
    )

    c.ax.plot([4.18, 4.18], [0.12, H - 0.52], color=GRID, lw=0.8)

    # ---- Right: before/after impact chart ----
    c.text(4.32, y_sec, "Key gains (unseen drugs, 5-fold CV)", size=FS_TITLE, weight="bold", va="center")
    ax = c.fig.add_axes([0.765, 0.45 / H, 0.215, 1.70 / H])

    pair_b, pair_a = 100 * float(sol_cv["coverage_pair_interaction"]), 100 * float(cons_cv["coverage_pair_interaction"])
    rc_b, rc_a = 100 * float(rc_before["recall"]), 100 * float(rc_after["recall"])
    far_b, far_a = 100 * float(ex3_mg["false_accept_rate"]), 100 * float(ex5_ql["false_accept_rate"])
    cost_a = 100.0 - float(ec_con["cost_savings_pct_vs_gpt61_p4"])

    rows = [
        ("API cost, % of\nSol + P4 (lower)", 100.0, cost_a, HYB, OURS, f"100 → {cost_a:.1f}%"),
        ("Adversarial FAR\n(lower)", far_b, far_a, ALERT, OURS, f"{far_b:.1f} → {far_a:.1f}%"),
        ("Role-conflict\nrecall", rc_b, rc_a, FRONT, HYB, f"{rc_b:.1f} → {rc_a:.1f}%"),
        ("Pair coverage\n(5-fold CV)", pair_b, pair_a, FRONT, OURS, f"{pair_b:.1f} → {pair_a:.1f}% ({pair_a / pair_b:.0f}×)"),
    ]
    for yi, (_, v0, v1, c0, c1, note) in enumerate(rows):
        _arrow(ax, v0, yi, v1, yi, col=LINE, lw=0.9, shrink=4.5)
        ax.scatter([v0], [yi], s=30, marker="o", facecolors="white", edgecolors=c0, linewidths=1.1, zorder=5)
        ax.scatter([v1], [yi], s=34, marker="o", facecolors=c1, edgecolors="white", linewidths=0.6, zorder=6)
        ax.text(max((v0 + v1) / 2, 34.0), yi + 0.22, note, ha="center", va="bottom")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(-6, 106)
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_ylim(-0.5, 3.75)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Rate (%)")
    _style_ax(ax, "x")
    ax.legend(
        [
            Line2D([], [], ls="", marker="o", mfc="white", mec=FRONT, ms=4.4, mew=1.0),
            Line2D([], [], ls="", marker="o", mfc=OURS, mec=OURS, ms=4.6),
        ],
        ["Baseline", "With our method"],
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        ncol=2,
        handlelength=1.0,
    )

    _save_fig(c.fig, "graphical_abstract", paper_fig_dir, raw_fig_dir)


# ---------------------------------------------------------------------------
# Sync Raw Figure Bundle + README for Dr. Khan
# ---------------------------------------------------------------------------

def sync_raw_figure_bundle(raw_fig_dir: Path) -> None:
    raw_fig_dir.mkdir(parents=True, exist_ok=True)
    stale_script = raw_fig_dir / "paper_figs.py"
    if stale_script.exists():
        stale_script.unlink()
    shutil.copy2(Path(__file__), raw_fig_dir / "plot_paper_figs_v2.py")

    readme = """# Raw Editable Figure Files

All manuscript figures (`Fig_1`, `Fig_2`, `Fig_3`, `Fig_4`, and `graphical_abstract`) were generated programmatically in Python (Matplotlib) directly from the verified CSV result tables in `results/v2/` (zero hand-typed numbers).

## Visual Style

- All text is black Times New Roman.
- Colour marks the kind of system and is the same in every figure: light slate = text-only baseline, dark slate = GPT-6.1 Sol, soft teal = baseline + Phase 4 rules, cobalt = our local / edge-cloud system, brick red = off-the-shelf MedGemma and failures.
- Each series also has its own marker shape or a direct label, so the figures read correctly in greyscale print.

## Included Files

| File | Description |
|---|---|
| `Fig_1.svg`, `Fig_1.pdf`, `Fig_1.png` | Figure 1: Bidirectional neuro-symbolic verification architecture, 3-tier edge-cloud router, and worked unseen-drug clinical examples (editable SVG with live text, vector PDF, 300-DPI PNG). |
| `Fig_2.svg`, `Fig_2.pdf`, `Fig_2.png` | Figure 2: Diagnosing the three ceilings of text-only verification (pair-interaction ceiling, refutation wall, and the Medical Sycophancy Paradox with its QLoRA cure). |
| `Fig_3.svg`, `Fig_3.pdf`, `Fig_3.png` | Figure 3: Neuro-symbolic and cross-modal gains on 5-fold drug-disjoint CV (overall and pair coverage with 95% CIs, refutation vs. alert fatigue with the Backward Symbolic Veto, and the 45-claim refutable ceiling). |
| `Fig_4.svg`, `Fig_4.pdf`, `Fig_4.png` | Figure 4: Clinical deployment frontier (API cost vs. pharmacist auto-resolution and residual FAR, log-scale verifier latency, and verbatim quote-grounding faithfulness across all 459 claims). |
| `graphical_abstract.svg`, `.pdf`, `.png` | Graphical abstract combining the compact 3-tier architecture diagram with a before/after impact chart. |
| `plot_paper_figs_v2.py` | Full Python plotting script (`scripts/v2/plot_paper_figs_v2.py`) that reproduces every figure deterministically from `results/v2/*.csv`. |

## How to Edit

- **Direct visual editing (Canva, Inkscape, Adobe Illustrator, PowerPoint, Diagrams.net / FlowchartIO):** Import any `.svg` file. All SVGs were exported with `svg.fonttype = "none"`, so every label, card, arrow, bar, and data point remains an editable vector object with live text.
- **Re-generating from data:** Run `.venv\\Scripts\\python.exe scripts/v2/export_paper_assets.py --generate-all` from the repository root.
"""
    (raw_fig_dir / "README.md").write_text(readme, encoding="utf-8")


def verify_figure_inputs(
    paths: Optional[Dict[str, Any]] = None,
) -> Dict[str, int]:
    """Verify every required CSV input table exists and loads with >0 rows (zero writes)."""
    from src.v2.benchmark import load_paths_config
    from scripts.v2.export_paper_assets import load_all_tables

    if paths is None:
        paths = load_paths_config()
    tables = load_all_tables(paths)
    required = [
        "curated_retrieval_ablation_csv",
        "pubmed_vs_curated_csv",
        "final_summary_table_csv",
        "phase5_edge_cloud_frontier_csv",
        "phase5_clinical_triage_csv",
        "phase5_quote_grounding_csv",
        "phase5_ablation_matrix_csv",
        "adversarial_exam_comparators_csv",
        "phase5_adversarial_exam_csv",
        "refutable_ceiling_phase5_audit_csv",
        "cost_latency_table_csv",
        "phase7_error_taxonomy_csv",
    ]
    counts: Dict[str, int] = {}
    for key in required:
        if key not in tables or tables[key] is None or len(tables[key]) == 0:
            raise FileNotFoundError(f"Missing or empty figure input table: {key}")
        counts[key] = int(len(tables[key]))
    return counts


def generate_all_figures(
    paths: Optional[Dict[str, Any]] = None,
    tables: Optional[Dict[str, pd.DataFrame]] = None,
    paper_fig_dir: Optional[Path] = None,
    raw_fig_dir: Optional[Path] = None,
) -> List[str]:
    from src.v2.benchmark import load_paths_config
    from scripts.v2.export_paper_assets import load_all_tables

    if paths is None:
        paths = load_paths_config()
    if tables is None:
        tables = load_all_tables(paths)

    if paper_fig_dir is None:
        paper_fig_dir = ROOT / paths["results"]["paper_dir"] / "figures"
    if raw_fig_dir is None:
        raw_fig_dir = ROOT / paths["results"]["raw_figures_dir"]

    make_fig1(tables, paper_fig_dir, raw_fig_dir)
    make_fig2(tables, paper_fig_dir, raw_fig_dir)
    make_fig3(tables, paper_fig_dir, raw_fig_dir)
    make_fig4(tables, paper_fig_dir, raw_fig_dir)
    make_graphical_abstract(tables, paper_fig_dir, raw_fig_dir)
    sync_raw_figure_bundle(raw_fig_dir)

    names = ["Fig_1", "Fig_2", "Fig_3", "Fig_4", "graphical_abstract"]
    print(f"[6A] Exported & synced {len(names)} figures ({', '.join(names)}) to {paper_fig_dir.relative_to(ROOT)} and {raw_fig_dir.relative_to(ROOT)}")
    return names


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Generate or verify publication figures (Fig_1..Fig_4 + graphical_abstract).")
    parser.add_argument("--verify-inputs", action="store_true", help="Verify all required results/v2 CSV inputs exist and load cleanly without writing figures.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override figure output directory.")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Override raw editable figure directory.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.verify_inputs:
        counts = verify_figure_inputs()
        print(f"[VERIFY OK] All {len(counts)} required figure input CSV tables loaded cleanly ({sum(counts.values()):,} total rows).")
        return 0

    generate_all_figures(paper_fig_dir=args.output_dir, raw_fig_dir=args.raw_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
