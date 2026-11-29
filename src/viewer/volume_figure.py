"""Does the volume of a change come out right? Run for ANY prepared mesh:

    face3d\\Scripts\\python.exe -m src.viewer.volume_figure                       # head_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.volume_figure data\\female_head_mm.ply

The report gives the volume of the change per face region (surface_stats.region_change). Here that
number is checked against a KNOWN volume: the harness (src/synthetic/harness.py) adds a bump of known
height to the right cheek, moves the head and adds noise, aligns and measures, and the volume found in
the right-cheek region is compared with the volume that was added,
    truth = sum over the vertices of the first scan of (added height x vertex area).
No-change repeats give the FALSE volume: what all regions together report when nothing changed.

Output in results/<mesh name>/: m8_volume.png and the "volume_check" section of summary.json.
Limits: the same as the validation harness (simulated noise and rigid motion, one smooth bump shape,
the same mesh under both scans); a real swelling is not a cosine bump.
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.metrics.surface_stats import region_change, region_labels, vertex_areas
from src.synthetic.bumps import bump_shape
from src.synthetic.harness import Harness
from src.synthetic.sites import face_regions
from src.viewer.runs import load_target, out_dir_for, update_summary

HEIGHTS_MM = (-3.0, 1.0, 2.0, 3.0, 5.0)     # the validation heights, and one dent for the inward volume
SITE = "right cheek"


def run(mesh_arg=None, heights=HEIGHTS_MM, trials=3, noise_repeats=None, out_dir=None, progress=print):
    """Measure the found volume against the added one; save figure and summary. Returns the summary dict."""
    mesh, path = load_target(mesh_arg)
    out = out_dir_for(path, out_dir)
    h = Harness(mesh)
    noise_repeats = noise_repeats or config.SYNTHETIC["noise_repeats"]
    centres, _ = face_regions(h.v, config.UP_AXIS)
    labels = region_labels(h.v, centres, config.REPORT["site_reach_mm"])[h.head]
    areas = vertex_areas(h.v, np.asarray(mesh.triangles))
    radius, centre = config.SYNTHETIC["bump_radius_mm"], centres[SITE]
    shape_mm2 = float((bump_shape(np.linalg.norm(h.v - centre, axis=1), radius) * areas).sum())
    seeds = iter(np.random.SeedSequence(config.SYNTHETIC["random_seed"]).spawn(noise_repeats + len(heights) * trials))

    def measure(changes):
        d, _ = h.scan(changes, np.random.default_rng(next(seeds)))
        return h.smooth(d)[h.head]

    # the noise floor measured here exactly as the validation run does it (largest false peak over the no-change
    # repeats), with THIS run's noise: a saved floor may come from a scan session with other noise
    quiet = [measure([]) for _ in range(noise_repeats)]
    floor = float(max(np.abs(s).max() for s in quiet))
    false_ml = [sum(r["outward_ml"] + r["inward_ml"] for r in region_change(s, areas[h.head], labels, floor))
                for s in quiet]

    rows = []
    for height in heights:
        truth = abs(height) * shape_mm2 / 1000
        for _ in range(trials):
            region = next(r for r in region_change(measure([(centre, radius, height)]), areas[h.head], labels, floor)
                          if r["region"] == SITE)
            found = region["outward_ml"] if height > 0 else region["inward_ml"]
            rows.append({"height_mm": height, "truth_ml": round(truth, 3), "found_ml": found})
            progress(f"  {height:+g} mm: added {truth:.2f} ml, found {found:.2f} ml")

    ratios = np.array([r["found_ml"] / r["truth_ml"] for r in rows])
    summary = {"site": SITE, "bump_radius_mm": radius, "noise_floor_mm": round(floor, 3),
               "noise_repeats": noise_repeats, "sensor_noise_mm": config.SYNTHETIC["sensor_noise_mm"], "trials": rows,
               "found_fraction_by_height": {f"{hh:g}": round(float(np.mean([r["found_ml"] / r["truth_ml"] for r in rows
                                                                              if r["height_mm"] == hh])), 3)
                                            for hh in heights},
               "found_fraction_mean": round(float(ratios.mean()), 3),
               "false_volume_ml_max": round(float(max(false_ml)), 3)}
    png = out / "m8_volume.png"
    _figure(rows, summary, png)
    summary["figure"] = str(png)
    update_summary(out, path, mesh, "volume_check", summary)
    return summary


def _figure(rows, s, png):
    """Found volume against added volume; on the diagonal = exactly right."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    top = max(max(r["truth_ml"], r["found_ml"]) for r in rows) * 1.18           # room for the labels
    ax.plot([0, top], [0, top], color="#999999", lw=1, ls="--", label="found = added")
    ax.axhspan(0, s["false_volume_ml_max"], color="#fbbf24", alpha=0.25,
               label=f"false volume with no change (up to {s['false_volume_ml_max']:.2f} ml)")
    for sign, color, word in ((+1, "#b2182b", "swelling (outward)"), (-1, "#2166ac", "dent (inward)")):
        pts = [(r["truth_ml"], r["found_ml"]) for r in rows if np.sign(r["height_mm"]) == sign]
        if pts:
            ax.scatter(*zip(*pts), color=color, s=28, label=word, zorder=3)
    for height in dict.fromkeys(r["height_mm"] for r in rows):         # one label per height
        r = next(r for r in rows if r["height_mm"] == height)
        ax.annotate(f"{height:+g} mm", (r["truth_ml"], r["found_ml"]), textcoords="offset points",
                    xytext=(6, -10), fontsize=8, color="#444444")
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="volume added (ml)", ylabel="volume found in the region (ml)",
           title=f"Volume of a bump on the {s['site']} ({s['bump_radius_mm']:g} mm radius)\n"
                 f"found on average {s['found_fraction_mean'] * 100:.0f}% of the added volume")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Check the volume of a change against a known bump.")
    ap.add_argument("mesh", nargs="?", help="prepared mesh (default: config.DEFAULT_MESH)")
    ap.add_argument("--trials", type=int, default=3, help="simulated scans per height (default 3)")
    args = ap.parse_args()
    t0 = time.time()
    s = run(args.mesh, trials=args.trials)
    print(f"done in {time.time() - t0:.0f} s; saved {s['figure']}")
    print(f"found on average {s['found_fraction_mean'] * 100:.0f}% of the added volume "
          f"(noise floor {s['noise_floor_mm']:.2f} mm from {s['noise_repeats']} no-change scans); "
          f"false volume with no change: up to {s['false_volume_ml_max']:.2f} ml")


if __name__ == "__main__":
    main()
