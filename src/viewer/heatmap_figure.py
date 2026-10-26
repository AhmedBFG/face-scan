"""Save a signed-distance heatmap figure for ANY prepared mesh. Run from the repo root:

    face3d\\Scripts\\python.exe -m src.viewer.heatmap_figure                        # head_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.heatmap_figure data\\female_head_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.heatmap_figure data\\x_mm.ply --out-dir results\\try1

Output goes to results/<mesh name>/ (m2_heatmap.png + summary.json), independent of
every other mesh's results, so runs can be compared (src/viewer/compare_meshes.py).

Demonstration on a SIMULATED change (real repeat scans do not exist yet): the
reference is the given mesh; the "later scan" is the same mesh with a +3 mm outward
bump on the -x cheek and a -2 mm inward dent on the +x cheek (+x = subject's left for
an un-mirrored mesh), then moved rigidly and re-aligned with the stable-region ICP.
The cheek spots are found from the head's own proportions (runs.cheek_points), so the
script works on heads of any size. Because the truth is known, the figure can be
checked by eye, and the summary records how much of the truth was recovered.
The figure shows a face, so results/ is git-ignored by default.
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

import config
from src.core.alignment import icp_align
from src.core.distance import distance_colors, signed_distance
from src.metrics.surface_stats import distance_stats
from src.viewer.runs import cheek_points, load_target, out_dir_for, scale_of, update_summary

BUMP_MM, DENT_MM = +3.0, -2.0
EULER_DEG, SHIFT_MM = (7, -5, 6), (6, -4, 5)


def smooth_bump(vertices, centre, radius_mm, height_mm):
    """Cosine bump: full height at the centre, smoothly 0 at radius_mm."""
    d = np.linalg.norm(vertices - centre, axis=1)
    return np.where(d < radius_mm, height_mm * 0.5 * (1 + np.cos(np.pi * d / radius_mm)), 0.0)


def run(mesh_arg=None, out_dir=None):
    """Simulate a change on the mesh, align, measure, save figure + summary.
    Returns the summary dict (also written to summary.json)."""
    ref, path = load_target(mesh_arg)
    out = out_dir_for(path, out_dir)
    v = np.asarray(ref.vertices)
    radius = config.SYNTHETIC["bump_radius_mm"]

    neg_x, pos_x, snap_mm = cheek_points(v, config.UP_AXIS)

    # Build the "later scan": bump and dent along the surface normals.
    amounts = smooth_bump(v, neg_x, radius, BUMP_MM) + smooth_bump(v, pos_x, radius, DENT_MM)
    later = o3d.geometry.TriangleMesh(ref)
    later.vertices = o3d.utility.Vector3dVector(v + np.asarray(ref.vertex_normals) * amounts[:, None])
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", EULER_DEG, degrees=True).as_matrix()
    T[:3, 3] = SHIFT_MM
    later.transform(T)
    later.compute_vertex_normals()

    align = icp_align(later, ref)
    later.transform(align.transform)

    res = signed_distance(later, ref)
    stats = distance_stats(res.signed_mm, outward_threshold_mm=1.0)
    colors = distance_colors(res.signed_mm)
    p = np.asarray(later.vertices)
    sat = config.HEATMAP["saturation_mm"]

    # How much of the truth came back? Vertex i of the later scan is vertex i of the
    # reference, so distances to the bump centres are measured on the reference.
    d_neg = np.linalg.norm(v - neg_x, axis=1)
    d_pos = np.linalg.norm(v - pos_x, axis=1)
    sd = res.signed_mm
    bump_measured = float(np.nanmean(sd[d_neg < 3.0]))
    dent_measured = float(np.nanmean(sd[d_pos < 3.0]))
    far = (d_neg > 2 * radius) & (d_pos > 2 * radius)
    background_mean_abs = float(np.nanmean(np.abs(sd[far])))

    fig, ax = plt.subplots(1, 4, figsize=(18, 5.5), gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    # Painter's order: draw the points farthest from the viewer first. With Y up and
    # the face along +Z, +X is the subject's left, so a camera at +X sees the left side.
    views = [("Seen from +x (subject's left side)", 2, 1, 0, +1),
             ("Seen from +z (front)", 0, 1, 2, +1),
             ("Seen from -x (subject's right side)", 2, 1, 0, -1)]
    for a, (title, xi, yi, depth_axis, sgn) in zip(ax[:3], views):
        order = np.argsort(sgn * p[:, depth_axis])
        xx = p[order, xi] * (-1 if sgn < 0 and xi == 2 else 1)
        a.scatter(xx, p[order, yi], s=1.5, c=colors[order])
        a.set_title(title); a.set_aspect("equal"); a.set_xlabel("mm"); a.set_ylabel("mm")

    ax[3].hist(res.signed_mm[res.valid], bins=80, color="gray")
    ax[3].set_yscale("log"); ax[3].set_xlabel("signed distance (mm)"); ax[3].set_ylabel("vertices")
    ax[3].set_title("Distribution (log scale)\n"
                    f"mean |d| {stats['mean_abs_mm']:.2f} mm, p95 {stats['p95_abs_mm']:.2f} mm\n"
                    f"max out {stats['max_outward_mm']:.2f} / in {stats['max_inward_mm']:.2f} mm")

    sm = plt.cm.ScalarMappable(norm=plt.Normalize(-sat, sat), cmap=config.HEATMAP["colormap"])
    fig.colorbar(sm, ax=ax[:3], shrink=0.7, label=f"signed distance (mm), saturates at +-{sat:g}\n"
                                                    "red = outward, blue = inward")
    fig.suptitle(f"Milestone 2: signed-distance heatmap on a SIMULATED change | {path.name} | "
                 f"{BUMP_MM:+g} mm bump on the -x cheek (subject's right), {DENT_MM:+g} mm dent on the +x "
                 f"cheek (subject's left)\nmesh scale {scale_of(path)}; the faint pattern away from the "
                 "changes is the alignment residual, not real change", fontsize=10, y=1.06)
    png = out / "m2_heatmap.png"
    fig.savefig(png, dpi=130, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "simulated_bump_mm": BUMP_MM,
        "simulated_dent_mm": DENT_MM,
        "bump_radius_mm": radius,
        "cheek_snap_distance_mm": round(snap_mm, 2),
        "bump_measured_mm": round(bump_measured, 3),
        "dent_measured_mm": round(dent_measured, 3),
        "background_mean_abs_mm": round(background_mean_abs, 3),
        "alignment_rmse_mm": round(align.rmse_mm, 4),
        "stats": {k: round(val, 4) for k, val in stats.items()},
        "figure": str(png),
    }
    update_summary(out, path, ref, "heatmap", summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Heatmap demo figure for any prepared mesh.")
    ap.add_argument("mesh", nargs="?", help="prepared mesh (default: config.DEFAULT_MESH)")
    ap.add_argument("--out-dir", help="output folder (default: results/<mesh name>/)")
    args = ap.parse_args()
    s = run(args.mesh, args.out_dir)
    print("saved", s["figure"])
    print(f"bump {s['simulated_bump_mm']:+g} mm -> measured {s['bump_measured_mm']:+.2f} mm | "
          f"dent {s['simulated_dent_mm']:+g} mm -> measured {s['dent_measured_mm']:+.2f} mm | "
          f"background mean |d| {s['background_mean_abs_mm']:.2f} mm")
    for k, val in s["stats"].items():
        print(f"  {k}: {val:.3f}")
    print(f"  ICP rmse {s['alignment_rmse_mm']:.3f} mm")
    if s["cheek_snap_distance_mm"] > 15:
        print(f"WARNING: the cheek spot was {s['cheek_snap_distance_mm']} mm from any vertex; "
              "the simulated changes may not sit on the face (check the figure)")


if __name__ == "__main__":
    main()
