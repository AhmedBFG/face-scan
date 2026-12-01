"""Confidence map: how sure is the change map of one comparison?

    face3d\\Scripts\\python.exe -m src.ai.report --confidence            (the demo, with the map in the PDF)
    face3d\\Scripts\\python.exe -m src.ai.confidence                      (the check below, results/confidence/)

The noise floor is ONE number for the whole head: the largest false change seen when nothing changed. It does not
say how much a particular reading could have come out differently. Two things make a reading wobble:
  * the alignment: ICP stops at a slightly different line-up from a slightly different start, and a line-up that
    is off by a fraction of a degree tilts the whole map;
  * the scanner's noise: a second scan of the same face would carry a different draw of noise.
So the comparison is done again `runs` times (config.CONFIDENCE). Each time the aligned second scan gets a fresh
draw of simulated noise (the size and kind the noise floor was measured with) and a small turn and shift, and is
aligned and measured exactly like the comparison itself (same smoothing, same head area). The re-runs differ from
each other by one draw of noise and one alignment, so their spread (standard deviation s) is how much ONE reading
wobbles. A repeat scan of the same face differs from this one by two such draws, so it would likely (9 times out of
10, config "likely") read within  reading +- 1.645 x sqrt(2) x s. That is the range given for the largest outward
and inward change ("2.4 mm, a repeat scan would likely read 2.2-2.7 mm") and, per point, the range the classes use.
Checked by main(): fresh simulated scans of the same change must fall inside about 9 times in 10.

Each point is put in one of three classes, against the noise floor F:
  clearly changed   every likely reading is beyond F on the same side (low > F, or high < -F)
  within the noise  every likely reading is inside -F..F
  possibly changed  the rest: the readings reach across F
Without a noise floor there are no classes, only the ranges.

What it does NOT cover: the first scan's own noise (it is treated as clean, as for the noise floor), a scanner
whose noise is unlike the simulated one (the spread is only as right as the simulated noise), and every cause the
program cannot see (expression, pose, hair). It assumes the readings wobble evenly up and down (a normal spread).
"""
import argparse

import matplotlib
import numpy as np
import open3d as o3d
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import config  # noqa: E402
from src.core.alignment import icp_align  # noqa: E402
from src.core.distance import signed_distance  # noqa: E402
from src.metrics.surface_stats import vertex_areas  # noqa: E402
from src.synthetic.harness import Harness, random_motion  # noqa: E402
from src.viewer import plotting as P  # noqa: E402

CLASSES = ("clearly changed", "possibly changed", "within the noise")


def classify(low, high, floor):
    """Per point: 'out' / 'in' (clearly changed outward / inward), 'possible' or 'within' (see the module text).
    `low` / `high` are the likely range of each point's reading (mm), `floor` the noise floor (mm)."""
    low, high = np.asarray(low), np.asarray(high)
    out = np.full(low.shape, "possible", dtype=object)
    out[(high <= floor) & (low >= -floor)] = "within"
    out[low > floor] = "out"
    out[high < -floor] = "in"
    return out


def readings(ref, aligned, floor_noise=None, runs=None, seed=None, progress=None):
    """The comparison again `runs` times with fresh noise and a nudged start (module text).

    Returns (harness of `aligned`, fields: runs+1 x n_points smoothed readings on the head, NaN off it, the first
    row being the comparison itself; failed: how many re-runs could not be aligned). `floor_noise` is the
    {mm, kind} the noise floor was measured with (default config.SYNTHETIC)."""
    c = config.CONFIDENCE
    runs = c["runs"] if runs is None else runs
    noise = floor_noise or {}
    cfg = {**config.SYNTHETIC, "sensor_noise_mm": noise.get("mm", config.SYNTHETIC["sensor_noise_mm"]),
           "noise_kind": noise.get("kind", config.SYNTHETIC.get("noise_kind", "independent")),
           "max_rotation_deg": c["nudge_rotation_deg"], "max_shift_mm": c["nudge_shift_mm"]}
    h = Harness(aligned, cfg)                     # its smoothing and head area: the comparison's own (measure_change)

    def field(mesh):
        return np.where(h.head, h.smooth(signed_distance(mesh, ref).signed_mm), np.nan)

    fields, failed = [field(aligned)], 0
    rng = np.random.default_rng(c["random_seed"] if seed is None else seed)
    for k in range(runs):
        m = o3d.geometry.TriangleMesh(aligned)
        m.vertices = o3d.utility.Vector3dVector(np.asarray(m.vertices) + h.noise(rng))
        m.transform(random_motion(rng, cfg))
        try:
            m.transform(icp_align(m, ref).transform)
        except ValueError:                        # the alignment's own alarm: leave this run out, but count it
            failed += 1
        else:
            m.compute_vertex_normals()
            fields.append(field(m))
        if progress:
            progress(k + 1, runs)
    return h, np.array(fields), failed


def half_width_factor():
    """How many standard deviations of one reading the 'likely' range reaches each side (1.645 x sqrt(2) = 2.33
    for 9 in 10; module text)."""
    return float(norm.ppf(0.5 + config.CONFIDENCE["likely"] / 2) * np.sqrt(2.0))


def likely_range(reading, reruns):
    """[low, high] where a repeat scan would likely read, from this reading and the re-runs' readings."""
    half = half_width_factor() * float(np.std(reruns, ddof=1))
    return [round(float(reading) - half, 2), round(float(reading) + half, 2)]


def summarize(aligned, h, fields, floor, failed):
    """The confidence part of the report from the readings (row 0: the comparison itself, then the re-runs): the
    likely range of the largest outward and inward change, and (with a floor) the share of the head area in each
    class. Also returns the per-point classes (None without a floor) for the map. None when fewer than two re-runs
    could be aligned (no spread to measure)."""
    if len(fields) < 3:
        return None, None
    out = {"runs": len(fields) - 1, "failed_runs": failed, "likely": config.CONFIDENCE["likely"]}
    head = fields[:, h.head]                      # off the head nothing is measured (NaN)
    for label, sign in (("outward", 1.0), ("inward", -1.0)):
        peaks = np.nanmax(sign * head, axis=1)
        out[f"{label}_range_mm"] = [max(x, 0.0) for x in likely_range(peaks[0], peaks[1:])]  # a size is never < 0
    if floor is None:
        return {**out, "shares": None}, None
    half = half_width_factor() * np.nanstd(head[1:], axis=0, ddof=1)
    head_cls = classify(head[0] - half, head[0] + half, floor)
    areas = vertex_areas(np.asarray(aligned.vertices), np.asarray(aligned.triangles))[h.head]
    share = {name: float(areas[np.isin(head_cls, keys)].sum() / areas.sum())
             for name, keys in zip(CLASSES, (("out", "in"), ("possible",), ("within",)))}
    out["shares"] = {k: round(v, 4) for k, v in share.items()}
    out["clear_area_cm2"] = round(float(areas[np.isin(head_cls, ("out", "in"))].sum()) / 100.0, 1)
    cls = np.full(len(h.head), None, dtype=object)
    cls[h.head] = head_cls
    return out, cls


def save_map(aligned, classes, summary, png):
    """Three views of the second scan coloured by class (light grey off the head)."""
    col = config.CONFIDENCE["colors"]
    p = np.asarray(aligned.vertices)
    if not aligned.has_vertex_normals():
        aligned.compute_vertex_normals()
    n = np.asarray(aligned.vertex_normals)
    rgb = np.array([matplotlib.colors.to_rgb(col.get(c, "#f2f2f2") if c else "#f2f2f2") for c in classes])
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.8))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.83, bottom=0.12, wspace=0.03)
    for ax, view, title in zip(axes, ("right", "front", "left"),
                               ("Seen from the subject's right side", "Seen from the front", "Seen from the subject's left side")):
        # only the surface facing the viewer: scattered points leave gaps, and through them the far cheek's
        # colours showed in the side views (the near points are drawn on top, but do not cover everything)
        facing = P.project(n, view)[2] > -0.2
        P.draw_points(ax, p[facing], view, colors=rgb[facing], s=1.6)
        P.frame_view(ax, p, view, headroom=0.1)
        P.panel_title(ax, "", title)
    s = summary["shares"]

    def pct(x):                                   # a few tenths of a percent must not print as "0%"
        return f"{x * 100:.1f}%" if x < 0.1 else f"{x * 100:.0f}%"
    labels = [("out", "clearly changed outward"), ("in", "clearly changed inward"),
              ("possible", f"possibly changed ({pct(s['possibly changed'])} of the head)"),
              ("within", f"within the noise ({pct(s['within the noise'])})")]
    handles = [plt.Line2D([], [], marker="o", ls="", color=col[k], markersize=9, label=t) for k, t in labels]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    P.figure_header(fig, "How sure: where the change map can be trusted",
                    f"{summary['runs']} re-runs with fresh simulated noise and a nudged alignment; "
                    f"clearly changed = {s['clearly changed'] * 100:.1f}% of the head ({summary['clear_area_cm2']:g} cm²)")
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png


def confidence(ref, aligned, floor, floor_noise=None, png=None, runs=None, seed=None, progress=None):
    """Everything above for one comparison: the summary dict for analysis["change"]["confidence"] (with "png",
    the map, when a floor and a png path are given)."""
    h, fields, failed = readings(ref, aligned, floor_noise, runs, seed, progress)
    summary, classes = summarize(aligned, h, fields, floor, failed)
    if summary is None:
        return {"runs": len(fields) - 1, "failed_runs": failed, "png": None,
                "note": "too few re-runs could be aligned to measure a spread"}
    summary["png"] = str(save_map(aligned, classes, summary, png)) if png is not None and classes is not None else None
    return summary


def main():
    """The check: are the ranges honest? Several demo comparisons (the same simulated change, each with its own
    noise and pose) each get their ranges; fresh demo scans are compared the normal way. A fair 9-in-10 range holds
    about 9 in 10 of the fresh readings. Writes the map of the first one to results/confidence/."""
    from src.ai.report import demo_later_scan
    from src.viewer.runs import load_target
    ap = argparse.ArgumentParser(description="Check the confidence ranges against fresh simulated scans.")
    ap.add_argument("--bases", type=int, default=5, help="demo comparisons that get ranges (default 5)")
    ap.add_argument("--fresh", type=int, default=20, help="fresh demo scans read against each range (default 20)")
    ap.add_argument("--floor", type=float, default=0.6, help="noise floor for the classes (mm)")
    args = ap.parse_args()
    ref, _ = load_target(None)

    def aligned_of(later):
        later.transform(icp_align(later, ref).transform)
        later.compute_vertex_normals()
        return later

    fresh = {"outward": [], "inward": []}
    for i in range(args.fresh):
        aligned = aligned_of(demo_later_scan(ref, seed=1000 + i))
        h = Harness(aligned)
        f = np.where(h.head, h.smooth(signed_distance(aligned, ref).signed_mm), np.nan)
        fresh["outward"].append(float(np.nanmax(f)))
        fresh["inward"].append(float(np.nanmax(-f)))
    print("fresh readings: " + "; ".join(f"{k} {min(v):.2f}-{max(v):.2f} mm (mean {np.mean(v):.2f})"
                                         for k, v in fresh.items()))
    inside, total = {"outward": 0, "inward": 0}, 0
    for b in range(args.bases):
        png = config.RESULTS_DIR / "confidence" / "m11_confidence.png" if b == 0 else None
        s = confidence(ref, aligned_of(demo_later_scan(ref, seed=500 + b)), args.floor, png=png, seed=b)
        hits = {k: sum(s[f"{k}_range_mm"][0] <= x <= s[f"{k}_range_mm"][1] for x in v) for k, v in fresh.items()}
        print(f"comparison {b + 1}: outward {s['outward_range_mm']} mm holds {hits['outward']}/{args.fresh}, inward "
              f"{s['inward_range_mm']} mm holds {hits['inward']}/{args.fresh}; clearly changed "
              f"{s['shares']['clearly changed'] * 100:.1f}% of the head, possibly {s['shares']['possibly changed'] * 100:.1f}%"
              f"; failed re-runs {s['failed_runs']}" + (f"; map {s['png']}" if s["png"] else ""))
        for k in inside:
            inside[k] += hits[k]
        total += args.fresh
    print(f"inside the range: outward {inside['outward']}/{total}, inward {inside['inward']}/{total} "
          f"(a fair {config.CONFIDENCE['likely']:.0%} range: about {config.CONFIDENCE['likely'] * total:.0f})")


if __name__ == "__main__":
    main()
