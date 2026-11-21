"""Milestone 3: how small a change can the pipeline find? Run for ANY prepared mesh:

    face3d\\Scripts\\python.exe -m src.viewer.validation_figure                       # head_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.validation_figure data\\female_head_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.validation_figure data\\x_mm.ply --quick  # fast check

Adds bumps of 1, 2, 3 and 5 mm at four places (config.SYNTHETIC), runs the real pipeline
on each simulated scan (random motion + sensor noise, alignment, signed distance) and
compares with the truth; also runs the no-change case to measure the noise floor. Details
and limits: src/synthetic/harness.py.

Output in results/<mesh name>/: m3_validation.png (plain-language figure), m3_trials.csv
(one row per simulated scan) and the "validation" section of summary.json, which
src/viewer/compare_meshes.py puts into the comparison table.
The figure shows a face, so results/ is git-ignored by default.
"""

import argparse
import csv
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.synthetic.harness import Harness, trials_as_rows
from src.synthetic.sites import face_sites_with_notes
from src.viewer import plotting as P
from src.viewer.runs import load_target, out_dir_for, scale_of, update_summary

SITE_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]


def _rate_color(rate):
    """Swatch color for a detection rate: green = all found, red = none."""
    return "#2e9e5b" if rate >= 0.999 else ("#e0a030" if rate > 0 else "#c0392b")


def run(mesh_arg=None, out_dir=None, quick=False, progress=None, noise_mm=None, noise_kind=None):
    """Run the harness on a mesh, save figure + csv + summary. Returns the summary dict.
    noise_mm / noise_kind replace config.SYNTHETIC's sensor noise (size, and 'independent' or 'smooth'); the
    simulated scan session uses them so that the floor is measured with the noise its scans were made with."""
    mesh, path = load_target(mesh_arg)
    out = out_dir_for(path, out_dir)
    v = np.asarray(mesh.vertices)
    sites, in_stable, notes = face_sites_with_notes(v, config.UP_AXIS)
    cfg = dict(config.SYNTHETIC)
    if noise_mm is not None:
        cfg["sensor_noise_mm"] = noise_mm
    if noise_kind is not None:
        cfg["noise_kind"] = noise_kind
    harness = Harness(mesh, cfg)
    if quick:
        result = harness.run(sites, in_stable, trials=1, noise_repeats=2, progress=progress)
    else:
        result = harness.run(sites, in_stable, progress=progress)
    s = result.summary()
    radius = result.settings["bump_radius_mm"]
    heights = result.settings["heights_mm"]
    names = list(sites)
    color_of = {n: SITE_COLORS[i % len(SITE_COLORS)] for i, n in enumerate(names)}
    floor = result.noise_floor_mm
    scale = scale_of(path)

    # numbers used in the text
    ratio = {}   # how much of the true size each site reads back
    for n in names:
        rows = [t for t in result.trials if t.site == n]
        ratio[n] = float(np.mean([t.found_height_mm / t.height_mm for t in rows]))
    weakest = min(ratio, key=ratio.get)
    n_bumps = len(result.trials)

    fig = plt.figure(figsize=(16, 11.8))
    outer = fig.add_gridspec(2, 1, left=0.04, right=0.985, top=0.855, bottom=0.075,
                             hspace=0.28, height_ratios=[1.1, 1])
    top = outer[0].subgridspec(1, 3, wspace=0.28)
    bottom = outer[1].subgridspec(1, 3, wspace=0.05)
    # panel 1 holds two small views (front + side): a site that is in the wrong place, e.g. a
    # chin marker sitting on the mouth, is obvious from the side but easy to miss from the front
    views = top[0, 0].subgridspec(1, 2, wspace=0.02)
    axMap, axSide = fig.add_subplot(views[0, 0]), fig.add_subplot(views[0, 1])
    axSize, axLoc = fig.add_subplot(top[0, 1]), fig.add_subplot(top[0, 2])
    axFound, axNoise, axRead = (fig.add_subplot(bottom[0, i]) for i in range(3))
    P.figure_header(fig, "Step 3: how small a change can we trust?",
                    "We add changes of a known size to a computer model of a head, run the whole program, "
                    "and check how much of each change it finds - and what it 'finds' when nothing changed.")

    # 1: where
    for ax, view in ((axMap, "front"), (axSide, "left")):
        P.draw_points(ax, v, view, color=P.GRAY, s=1.0)
        for i, n in enumerate(names):
            h, vv, _ = P.project(np.asarray([sites[n]]), view)
            ax.scatter(h, vv, s=210, color=color_of[n], edgecolor="white", linewidth=1.3, zorder=5)
            ax.text(h[0], vv[0], str(i + 1), ha="center", va="center", color="white", fontsize=9,
                    fontweight="bold", zorder=6)
        P.frame_view(ax, v, view, headroom=0.05, bar_mm=50 if view == "front" else None)
    # title at the same height as the other panels' titles (the two small axes shrink to the
    # heads' width, so a normal axes title would sit on top of the head)
    pos = axMap.get_position()
    fig.text(pos.x0, axSize.get_position().y1 + 0.012,
             "1  Where we added the test changes (one at a time):\n    front view, and side view on the right",
             fontsize=P.TITLE_SIZE, fontweight="bold", ha="left", va="bottom")
    fig.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=color_of[n], markersize=8,
                                   label=f"{i + 1}  {n}") for i, n in enumerate(names)],
               loc="upper left", bbox_to_anchor=(pos.x0, axMap.get_position().y0 - 0.02),
               ncol=2, frameon=False, fontsize=9.5)
    if notes:
        fig.text(0.015, 0.905, "NOTE: " + " ".join(notes), color="#c0392b", fontsize=11, fontweight="bold",
                 va="top", ha="left")

    def style(ax):
        ax.grid(True, color="0.9", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=9.5)

    offsets = {n: (i - (len(names) - 1) / 2) * 0.13 for i, n in enumerate(names)}

    # 2: size
    style(axSize)
    top_h = max(heights)
    axSize.axhspan(0, floor, color="0.88", zorder=0)
    axSize.text(0.05, floor / 2, f"noise floor {floor:.2f} mm: changes below this\ncannot be trusted",
                va="center", ha="left", fontsize=8.5, color="0.35")
    axSize.plot([0, top_h + 0.5], [0, top_h + 0.5], ls="--", color="0.3", lw=1.2)
    axSize.annotate("perfect: found = added", xy=(3.4, 3.4), xytext=(3.55, 1.6), fontsize=9, color="0.3",
                    arrowprops=dict(arrowstyle="-|>", color="0.3", lw=1.0))
    for n in names:
        rows = [t for t in result.trials if t.site == n]
        axSize.scatter([t.height_mm + offsets[n] for t in rows], [abs(t.found_height_mm) for t in rows],
                       s=36, color=color_of[n], alpha=0.9, zorder=3)
    axSize.set_xlim(0, top_h + 0.6)
    axSize.set_ylim(0, top_h + 0.6)
    axSize.set_xticks(heights)
    axSize.set_xlabel("size of the change we added (mm)", fontsize=10.5)
    axSize.set_ylabel("size the program found (mm)", fontsize=10.5)
    P.panel_title(axSize, "2", "Size: how much of each change did it find?")

    # 3: location
    style(axLoc)
    cap = 1.6 * radius
    # Scale: zoom to the errors that occurred (the bump radius is a reference, not the axis range).
    worst = max(t.location_error_mm for t in result.trials)
    ymax = min(cap, max(6.0, 1.25 * worst))
    if radius < ymax * 1.05:
        axLoc.axhline(radius, ls="--", color="0.3", lw=1.2)
        axLoc.text(0.06, radius + 0.025 * ymax, f"bump radius ({radius:g} mm)", fontsize=9, color="0.3")
    else:
        axLoc.text(0.98, 0.97, f"for scale: each bump is {radius:g} mm in radius", transform=axLoc.transAxes,
                   ha="right", va="top", fontsize=9, color="0.3")
    for n in names:
        rows = [t for t in result.trials if t.site == n]
        loc = np.array([t.location_error_mm for t in rows])
        x = np.array([t.height_mm + offsets[n] for t in rows])
        axLoc.scatter(x, np.minimum(loc, ymax), s=36, color=color_of[n], alpha=0.9, zorder=3, marker="o")
        far = loc > ymax
        if far.any():
            axLoc.scatter(x[far], np.full(far.sum(), ymax), s=70, color=color_of[n], marker="^", zorder=4)
    axLoc.set_xlim(0, top_h + 0.6)
    axLoc.set_ylim(0, ymax * 1.05)
    axLoc.set_xticks(heights)
    axLoc.set_xlabel("size of the change we added (mm)", fontsize=10.5)
    axLoc.set_ylabel("how far off its position was (mm)", fontsize=10.5)
    P.panel_title(axLoc, "3", "Position: how far off was it about where the change is?")

    # 4: detection table
    rows = []
    for h in heights:
        a = s["per_height"][f"{h:g}"]
        rows.append((_rate_color(a["detection_rate"]), f"{a['detection_rate'] * 100:.0f}%",
                     f"of the {h:g} mm changes found ({a['detected']} of {a['n']}), "
                     f"read as {a['found_mean_mm']:.1f} mm"))
    P.stat_rows(fig, axFound, "Can it find a change of this size?", rows, y0=0.80, step=0.15,
                note="Found = clearly above the noise floor, the right way round (bulge or dent) "
                     "and within one bump radius of the true place.")

    # 5: noise floor
    P.text_panel(fig, axNoise, "The noise floor", [
        (f"{floor:.2f} mm", dict(bold=True, color=P.TEAL)),
        f"What the program reports when nothing changed: in {result.noise_repeats} scans of an unchanged head, the biggest false change anywhere was "
        f"{floor:.2f} mm (on average {result.noise_floor_mean_mm:.2f} mm).",
        f"So a change smaller than about {floor:.1f} mm cannot be told apart from noise; a bigger one stands out. "
        "Reports should always name this number.",
        f"It comes from the fuzz we simulated ({result.settings['sensor_noise_mm']:g} mm per point) plus a small "
        "leftover alignment error.",
    ])

    # 6: what it means + limits
    smallest = s["smallest_height_always_found_mm"]
    stable_site = next((n for n in names if "stable" in n), None)
    blocks = [
        (f"Smallest change found every time: {smallest:g} mm" if smallest is not None
         else "No size was found every time.", dict(bold=True, color=P.TEAL)),
        f"Average size error: {s['overall']['size_error_mean_mm']:+.2f} mm. "
        f"Weakest place: {weakest}, where changes read as {ratio[weakest] * 100:.0f}% of their true size "
        "(one reason: distance is measured to the nearest point, which reads low on curved surfaces).",
    ]
    if stable_site:
        blocks.append(f"The top-of-head change lies on an area used for lining up; it read as "
                      f"{ratio[stable_site] * 100:.0f}% of its true size. That mixes surface curvature with "
                      "any pull on the lining up; this test cannot tell the two apart.")
    blocks.append(("Limits: simulated, random fuzz and a rigid turn - real scanners add correlated noise, "
                   "expression changes, hair and holes, so real results will be worse."
                   + (f" Millimetre sizes rely on an estimated model scale (x{scale:g})." if scale != 1.0 else ""),
                   dict(color="0.35")))
    P.text_panel(fig, axRead, "What this means", blocks)
    P.figure_footer(fig, f"Mesh: {path.name}   |   {n_bumps} simulated scans with a change + "
                         f"{result.noise_repeats} without")

    png = out / "m3_validation.png"
    fig.savefig(png, dpi=130)
    plt.close(fig)

    csv_path = out / "m3_trials.csv"
    rows = trials_as_rows(result)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = dict(s)
    summary["sites_in_stable_area"] = in_stable
    summary["site_notes"] = notes
    summary["site_positions_mm"] = {n: [round(float(c), 1) for c in p] for n, p in sites.items()}
    summary["size_ratio_by_site"] = {n: round(r, 3) for n, r in ratio.items()}
    summary["figure"] = str(png)
    summary["trials_csv"] = str(csv_path)
    summary["quick_run"] = bool(quick)
    update_summary(out, path, mesh, "validation", summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Validation harness figure for any prepared mesh.")
    ap.add_argument("mesh", nargs="?", help="prepared mesh (default: config.DEFAULT_MESH)")
    ap.add_argument("--out-dir", help="output folder (default: results/<mesh name>/)")
    ap.add_argument("--quick", action="store_true", help="1 trial per cell, 2 no-change repeats")
    ap.add_argument("--noise-mm", type=float, help="simulated noise per point (default: config.SYNTHETIC)")
    ap.add_argument("--noise-kind", choices=["independent", "smooth"], help="kind of noise (default: config.SYNTHETIC)")
    args = ap.parse_args()
    t0 = time.time()
    last = [0.0]

    def progress(done, total, label):
        if time.time() - last[0] > 5 or done == total:
            last[0] = time.time()
            print(f"  {done}/{total}  ({label})", flush=True)

    s = run(args.mesh, args.out_dir, quick=args.quick, progress=progress, noise_mm=args.noise_mm,
            noise_kind=args.noise_kind)
    print(f"done in {time.time() - t0:.0f} s; saved {s['figure']}")
    print(f"noise floor {s['noise_floor_mm']:.2f} mm (mean {s['noise_floor_mean_mm']:.2f}); "
          f"smallest height always found: {s['smallest_height_always_found_mm']} mm")
    for h, a in s["per_height"].items():
        print(f"  {h:>3} mm: found {a['detected']}/{a['n']}, read {a['found_mean_mm']:.2f} mm "
              f"(+-{a['found_std_mm']:.2f}), mean position error {a['location_error_mean_mm']:.1f} mm")


if __name__ == "__main__":
    main()
