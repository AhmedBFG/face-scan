"""Shared drawing helpers for the result figures, written for readers who know
nothing about the project: plain words, numbered steps, a scale bar instead of axis
numbers, callouts that point at the things being discussed, and a short text box
that says what you are looking at.

Conventions of the meshes (see prepare_mesh): millimeters, Y up, face looking along
+Z, +X = the subject's LEFT (for an un-mirrored mesh). A "view" is named after where
the camera stands:
    "left"  camera at +X: we see the subject's left side, face pointing right
    "front" camera at +Z: we look the subject in the face
    "right" camera at -X: we see the subject's right side, face pointing left
"""

import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

TITLE_SIZE = 12
BODY_SIZE = 10.5
GRAY = "0.72"
ORANGE = "#e8710a"
TEAL = "#0f8b6d"
PANEL_BG = "#f4f5f7"
FOOTER = "Prototype for visualization only - not a medical measurement device."


def project(points, view):
    """3D points -> (horizontal, vertical, depth) as seen from `view`.
    Depth grows toward the camera, so drawing in ascending depth puts the nearest
    surface on top (painter's algorithm; scatter has no z-buffer)."""
    p = np.asarray(points, dtype=float)
    if view == "left":
        return p[:, 2], p[:, 1], p[:, 0]
    if view == "front":
        return p[:, 0], p[:, 1], p[:, 2]
    if view == "right":
        return -p[:, 2], p[:, 1], -p[:, 0]
    raise ValueError(f"unknown view {view!r}")


def draw_points(ax, points, view, colors=None, color=GRAY, s=1.4, alpha=1.0, zorder=1):
    """Scatter the points of a mesh as seen from `view` (nearest on top)."""
    h, v, d = project(points, view)
    order = np.argsort(d)
    ax.scatter(h[order], v[order], s=s, linewidths=0, alpha=alpha, zorder=zorder,
               c=(np.asarray(colors)[order] if colors is not None else color))


def frame_view(ax, points, view, headroom=0.25, margin=0.04, bar_mm=50):
    """Fit the axes around `points`, hide the axis numbers and add a scale bar.
    `headroom` leaves empty space on top for callouts and legends."""
    h, v, _ = project(points, view)
    w, t = np.ptp(h), np.ptp(v)
    ax.set_xlim(h.min() - margin * w, h.max() + margin * w)
    ax.set_ylim(v.min() - margin * t, v.max() + headroom * t)
    ax.set_aspect("equal")
    ax.axis("off")
    if bar_mm:                                   # bar_mm=None: no scale bar (e.g. a second view)
        x0, y0 = h.min() + 0.02 * w, v.min() + 0.01 * t
        ax.plot([x0, x0 + bar_mm], [y0, y0], color="0.25", lw=2, solid_capstyle="butt")
        ax.text(x0 + bar_mm / 2, y0 + 0.012 * t, f"{bar_mm} mm", ha="center", va="bottom",
                fontsize=8.5, color="0.25")


def panel_title(ax, step, text):
    """Bold left-aligned title with a step number: '1  Start: ...'."""
    label = f"{step}  {text}" if step else text
    ax.set_title("\n".join(textwrap.wrap(label, 40)), fontsize=TITLE_SIZE, fontweight="bold",
                 loc="center", pad=8)


def legend(ax, items, loc="upper left"):
    """items: list of (color, label). Round color dots, no frame."""
    handles = [Line2D([], [], marker="o", ls="", color=c, markersize=7, label=lab)
               for c, lab in items]
    ax.legend(handles=handles, loc=loc, frameon=False, fontsize=9.5, handletextpad=0.3,
              borderaxespad=0.2)


def callout(ax, text, target_xy, text_xy, color="0.15", ha="left"):
    """Text at `text_xy` (axes fraction) with an arrow to `target_xy` (data coords)."""
    ax.annotate(text, xy=target_xy, xycoords="data", xytext=text_xy, textcoords="axes fraction",
                fontsize=9.5, color=color, ha=ha, va="top", fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=2, shrinkB=2),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=color, lw=1.0, alpha=0.95))


def text_panel(fig, ax, heading, blocks, fontsize=BODY_SIZE):
    """Fill a (blank) axes with a shaded box: a heading, then blocks of text.

    blocks: list of str or (str, dict(color=..., bold=True)). Each block is word-wrapped
    to the real width of the panel and stacked top to bottom with a gap between blocks.
    """
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc=PANEL_BG, ec="0.8", lw=0.8))
    box = ax.get_position()
    w_in, h_in = box.width * fig.get_figwidth(), box.height * fig.get_figheight()
    chars = max(24, int((w_in - 0.4) * 72 / (fontsize * 0.53)))
    line_h = fontsize * 1.38 / 72 / h_in           # one text line, as a fraction of panel height
    y = 1 - 0.07
    ax.text(0.04, y, heading, transform=ax.transAxes, fontsize=fontsize + 1.5, fontweight="bold",
            va="top", ha="left")
    y -= line_h * 1.9
    for block in blocks:
        text, style = (block, {}) if isinstance(block, str) else block
        # bold glyphs are ~12% wider, so bold blocks wrap earlier
        width = int(chars * 0.86) if style.get("bold") else chars
        wrapped = "\n".join(textwrap.fill(p, width) for p in text.split("\n"))
        n = wrapped.count("\n") + 1
        ax.text(0.04, y, wrapped, transform=ax.transAxes, fontsize=fontsize, va="top", ha="left",
                color=style.get("color", "0.15"), fontweight="bold" if style.get("bold") else "normal",
                linespacing=1.3)
        y -= line_h * (n + 0.9)


def figure_header(fig, title, subtitle):
    fig.text(0.015, 0.975, title, fontsize=18, fontweight="bold", va="top", ha="left")
    fig.text(0.015, 0.935, subtitle, fontsize=11.5, color="0.3", va="top", ha="left")


def figure_footer(fig, left_text):
    fig.text(0.015, 0.012, left_text, fontsize=8.5, color="0.4", va="bottom", ha="left")
    fig.text(0.985, 0.012, FOOTER, fontsize=8.5, color="0.4", va="bottom", ha="right")


def stat_rows(fig, ax, heading, rows, note=None, fontsize=BODY_SIZE, y0=0.72, step=0.2):
    """A shaded box with big percentages. rows: list of (swatch_color, big_text, label).
    Used where a histogram would need explaining: each row is one sentence with its
    number first ('99.7%  stayed within 1 mm')."""
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc=PANEL_BG, ec="0.8", lw=0.8))
    ax.text(0.04, 0.93, heading, transform=ax.transAxes, fontsize=fontsize + 1.5,
            fontweight="bold", va="top", ha="left")
    y = y0
    for color, big, label in rows:
        ax.add_patch(Rectangle((0.04, y - 0.055), 0.05, 0.11, transform=ax.transAxes,
                               fc=color, ec="0.4", lw=0.6))
        ax.text(0.12, y, big, transform=ax.transAxes, fontsize=24, fontweight="bold",
                va="center", ha="left")
        ax.text(0.43, y, textwrap.fill(label, 32), transform=ax.transAxes, fontsize=fontsize,
                va="center", ha="left", color="0.15", linespacing=1.3)
        y -= step
    if note:
        ax.text(0.04, 0.08, textwrap.fill(note, 46), transform=ax.transAxes, fontsize=fontsize,
                va="bottom", ha="left", color="0.35", linespacing=1.3)
