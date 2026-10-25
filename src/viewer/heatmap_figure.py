"""Save the milestone 2 result figure: a signed-distance heatmap on a head.

Run from the repo root:

    face3d\\Scripts\\python.exe -m src.viewer.heatmap_figure

Demonstration on a SIMULATED change (the real repeat scans do not exist yet):
the reference is head_mm.ply; the "later scan" is the same mesh with a 3 mm
outward bump on the -x cheek (subject's right) and a 2 mm inward dent on the +x
cheek (subject's left; +x = subject's left for an un-mirrored mesh), then
moved rigidly and re-aligned with the stable-region ICP from milestone 1.
Because the truth is known, the figure can be checked by eye: red where we added,
blue where we removed, neutral elsewhere.
The figure shows a face, so results/ is git-ignored by default.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

import config
from src.core.alignment import icp_align
from src.core.distance import distance_colors, signed_distance
from src.core.mesh_io import clean_mesh, load_mesh
from src.metrics.surface_stats import distance_stats


def smooth_bump(vertices, centre, radius_mm, height_mm):
    """Cosine bump: full height at the centre, smoothly 0 at radius_mm."""
    d = np.linalg.norm(vertices - centre, axis=1)
    return np.where(d < radius_mm, height_mm * 0.5 * (1 + np.cos(np.pi * d / radius_mm)), 0.0)


def main():
    ref = clean_mesh(load_mesh())
    v = np.asarray(ref.vertices)
    nose = v[np.argmax(v[:, 2])]

    def snap(offset):  # nearest surface vertex to a point relative to the nose
        p = nose + np.array(offset)
        return v[np.argmin(np.linalg.norm(v - p, axis=1))]

    neg_x, pos_x = snap((-45, -10, -40)), snap((45, -10, -40))

    # Build the "later scan": bump and dent along the surface normals.
    amounts = smooth_bump(v, neg_x, 20.0, +3.0) + smooth_bump(v, pos_x, 20.0, -2.0)
    later = o3d.geometry.TriangleMesh(ref)
    later.vertices = o3d.utility.Vector3dVector(v + np.asarray(ref.vertex_normals) * amounts[:, None])
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", (7, -5, 6), degrees=True).as_matrix()
    T[:3, 3] = (6, -4, 5)
    later.transform(T)
    later.compute_vertex_normals()

    align = icp_align(later, ref)
    later.transform(align.transform)

    res = signed_distance(later, ref)
    stats = distance_stats(res.signed_mm, outward_threshold_mm=1.0)
    colors = distance_colors(res.signed_mm)
    p = np.asarray(later.vertices)
    sat = config.HEATMAP["saturation_mm"]

    fig, ax = plt.subplots(1, 4, figsize=(18, 5.5), gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    # Painter's order: draw the points farthest from the viewer first.
    # Camera position decides which surface is on top. With Y up and the face along
    # +Z, +X is the subject's left, so a camera at +X sees the subject's left side.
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
    fig.suptitle("Milestone 2: signed-distance heatmap on a SIMULATED change "
                 "(+3 mm bump on the -x cheek = subject's right, -2 mm dent on the +x cheek = "
                 f"subject's left)\nmesh scale {config.MESH_SCALE} (estimate); the faint "
                 "pattern on neck/shoulders is the alignment residual, not real change",
                 fontsize=10, y=1.06)

    config.RESULTS_DIR.mkdir(exist_ok=True)
    out = config.RESULTS_DIR / "m2_heatmap.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)
    for k, val in stats.items():
        print(f"  {k}: {val:.3f}")
    print(f"  ICP rmse {align.rmse_mm:.3f} mm")


if __name__ == "__main__":
    main()
