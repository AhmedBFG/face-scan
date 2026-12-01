"""Time-lapse of one person's history: the change colour map of every visit, one after another, on the same face.

    face3d\\Scripts\\python.exe -m src.viewer.timelapse anna        # a stored person
    face3d\\Scripts\\python.exe -m src.viewer.timelapse --demo      # the simulated four-visit demo history

Why it works: each visit's second scan has its own points, but every visit of a person is measured against the
SAME first scan. So each comparison's smoothed change field is moved onto the first scan's points when it is
saved (report.field_on_first, history_store.save_field), and every frame colours the same points. The colour
scale is fixed (config.HEATMAP saturation_mm), so the same colour means the same millimetres in every frame.

Output: results/timelapse_<person>.gif (animation, for the window and the slides) and
results/timelapse_<person>.png (all visits side by side, for a document). The demo writes
results/<mesh>/m7_timelapse.gif and .png. Both show a face: results/ is git-ignored.
Limits: comparisons saved before the time-lapse existed have no field and are left out (the frame count says
so); the colours are the averaged field the numbers come from, so they read small sharp changes low too.
"""

import argparse
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import config
from src.ai import history_store
from src.ai.history_store import HistoryError
from src.core.distance import distance_colors
from src.viewer import plotting as P

VIOLET, NAVY = "#7c5cfa", "#0c1f66"
VIEWS = (("right", "subject's right side"), ("front", "front"), ("left", "subject's left side"))


def _sample(points):
    """The same random subset of points for every frame (fixed seed), so frames differ only in colour."""
    n = config.HISTORY["timelapse_points"]
    if len(points) <= n:
        return np.arange(len(points))
    return np.sort(np.random.default_rng(0).choice(len(points), n, replace=False))


def _change_text(e):
    if e["outward"] is None:
        return "could not be compared"
    def one(label, sign):
        c = e[label]
        judged = "" if c["above_floor"] else (" (no floor)" if e["noise_floor_mm"] is None else " (noise)")
        return f"{sign}{c['mm']:.1f} mm {c['where']}{judged}"
    return f"largest outward {one('outward', '+')}   |   largest inward {one('inward', '-')}"


def _frame(points, values, entry, i, frames, name):
    """One visit as an RGB picture (PIL)."""
    fig = plt.figure(figsize=(12, 5.6), dpi=80)
    sat = config.HEATMAP["saturation_mm"]
    for k, (view, title) in enumerate(VIEWS):
        ax = fig.add_axes([0.01 + k * 0.3, 0.2, 0.29, 0.62])
        P.draw_points(ax, points, view, colors=distance_colors(values, sat), s=2.0)
        P.frame_view(ax, points, view, headroom=0.05)
        ax.set_title(f"seen from the {title}", fontsize=9, color="0.3")
    fig.text(0.015, 0.97, f"{name}: visit {i + 1} of {len(frames)}, {entry['when']}", fontsize=16,
             fontweight="bold", color=NAVY, va="top")
    fig.text(0.015, 0.90, _change_text(entry) + ("   SIMULATED" if entry["simulated"] else ""), fontsize=10,
             color="0.25", va="top")
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(-sat, sat), cmap=config.HEATMAP["colormap"])
    cb = fig.colorbar(sm, cax=fig.add_axes([0.925, 0.25, 0.015, 0.52]))
    cb.set_label("mm moved since the first scan\nred = outward, blue = inward", fontsize=8)
    # time line: every visit at its date, this one filled
    days = [date.fromisoformat(e["when"]).toordinal() for e, _ in frames]
    tl = fig.add_axes([0.06, 0.07, 0.84, 0.06])
    tl.plot([min(days), max(days)], [0, 0], color="0.7", lw=2, zorder=1)
    for k, (d, (e, _)) in enumerate(zip(days, frames)):
        tl.scatter([d], [0], s=90 if k == i else 40, zorder=2, color=VIOLET if k == i else "white", edgecolors=VIOLET)
        tl.annotate(e["when"], (d, 0), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7.5,
                    color=NAVY if k == i else "0.5")
    pad = max(1, (max(days) - min(days)) * 0.04)
    tl.set(xlim=(min(days) - pad, max(days) + pad), ylim=(-1, 1))
    tl.axis("off")
    fig.text(0.985, 0.012, P.FOOTER, fontsize=7, color="0.5", ha="right", va="bottom")
    fig.canvas.draw()
    img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    plt.close(fig)
    return img


def _strip(points, frames, name, png):
    """All visits side by side (front view), for a document or a slide."""
    n = len(frames)
    width = 2.6 * n + 0.8
    fig, axes = plt.subplots(1, n, figsize=(width, 3.9), squeeze=False)
    fig.subplots_adjust(left=0.01, right=1 - 0.7 / width, top=0.8, bottom=0.04, wspace=0.03)
    sat = config.HEATMAP["saturation_mm"]
    for ax, (e, values) in zip(axes[0], frames):
        P.draw_points(ax, points, "front", colors=distance_colors(values, sat), s=1.2)
        P.frame_view(ax, points, "front", headroom=0.05)
        top = "-" if e["outward"] is None else f"+{e['outward']['mm']:.1f} / -{e['inward']['mm']:.1f} mm"
        ax.set_title(f"{e['when']}\n{top}", fontsize=9)
    fig.suptitle(f"{name}: change since the first scan\nred = outward, blue = inward", fontsize=10, color=NAVY)
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(-sat, sat), cmap=config.HEATMAP["colormap"])
    fig.colorbar(sm, cax=fig.add_axes([1 - 0.55 / width, 0.15, 0.012, 0.6])).ax.tick_params(labelsize=7)
    fig.savefig(png, dpi=120)
    plt.close(fig)


def render(points, frames, name, gif, png):
    """Write the animation and the strip for `frames` [(entry, values on `points`), ...]. Returns (gif, png)."""
    if not frames:
        raise HistoryError(f"no saved change fields for {name}: only comparisons made since the time-lapse exists "
                           "keep one (run the comparisons again, e.g. with folder mode)")
    # only the head was measured (NaN elsewhere): draw the points measured in any visit, so the face fills the frame;
    # a point missing in one visit (a hole in that scan) is drawn gray there
    measured = np.flatnonzero(np.any([np.isfinite(v) for _, v in frames], axis=0))
    if not len(measured):
        raise HistoryError(f"nothing to draw for {name}: no visit has a measured point on the first scan")
    idx = measured[_sample(np.asarray(points)[measured])]
    pts, frames = np.asarray(points)[idx], [(e, np.asarray(v)[idx]) for e, v in frames]
    images = [_frame(pts, v, e, i, frames, name) for i, (e, v) in enumerate(frames)]
    gif.parent.mkdir(parents=True, exist_ok=True)
    ms = int(config.HISTORY["timelapse_frame_s"] * 1000)
    # the last visit stays twice as long, so the end of the series can be read before it starts again
    images[0].save(gif, save_all=True, append_images=images[1:], duration=[ms] * (len(images) - 1) + [2 * ms], loop=0)
    _strip(pts, frames, name, png)
    return gif, png


def run(subject):
    """The time-lapse of a stored person: results/timelapse_<subject>.gif and .png."""
    points, frames = history_store.load_fields(subject)
    out = config.RESULTS_DIR
    return render(points, frames, subject, out / f"timelapse_{subject}.gif", out / f"timelapse_{subject}.png")


def main():
    ap = argparse.ArgumentParser(description="Animated change map of a person's history.")
    ap.add_argument("subject", nargs="?", help="a person stored in the history")
    ap.add_argument("--demo", action="store_true", help="the simulated four-visit demo history instead")
    args = ap.parse_args()
    try:
        if args.demo:
            from src.ai.history import demo_history          # loads the mesh and compares four times (~1 min)
            history, trend_png, (points, frames) = demo_history()
            gif, png = render(points, frames, "simulated demo", trend_png.with_name("m7_timelapse.gif"),
                              trend_png.with_name("m7_timelapse.png"))
        elif args.subject:
            gif, png = run(args.subject)
        else:
            ap.error("give a person's name or --demo")
    except HistoryError as e:
        raise SystemExit(str(e)) from None
    print("saved", gif)
    print("saved", png)


if __name__ == "__main__":
    main()
