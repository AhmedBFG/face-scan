"""Save a figure showing where the stable regions lie and how well ICP recovers a
known motion, for ANY prepared mesh. Run from the repo root:

    face3d\\Scripts\\python.exe -m src.viewer.alignment_figure                      # head_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.alignment_figure data\\female_head_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.alignment_figure data\\x_mm.ply --out-dir results\\try1

Output goes to results/<mesh name>/ (m1_alignment.png + summary.json), so different
meshes never overwrite each other and can be compared (src/viewer/compare_meshes.py).
Meshes must be in the working format (see src/core/prepare_mesh.py).

Left/middle: side and front views of the target with the stable regions colored
(check by eye that they sit on skull and ears, not on air).
Right: per-vertex distance after aligning a moved copy of the mesh (should be ~0).
The figure shows a face, so results/ is git-ignored by default.
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import config
from src.core.alignment import icp_align, region_boxes, points_in_boxes, transform_error
from src.core.orientation import find_nose_tip
from src.viewer.runs import load_target, out_dir_for, scale_of, update_summary

PROFILE = config.PROFILES[config.ACTIVE_PROFILE]

# A known motion, deliberately larger than anything the tests use.
EULER_DEG = (12, -10, 8)
SHIFT_MM = (12, -8, 10)


def run(mesh_arg=None, out_dir=None):
    """Align a moved copy of the mesh onto itself, save the figure and summary.
    Returns the summary dict (also written to summary.json)."""
    target, path = load_target(mesh_arg)
    out = out_dir_for(path, out_dir)
    v = np.asarray(target.vertices)

    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", EULER_DEG, degrees=True).as_matrix()
    T[:3, 3] = SHIFT_MM
    source = o3d.geometry.TriangleMesh(target)
    source.transform(T)
    source.compute_vertex_normals()

    result = icp_align(source, target)
    angle, dist = transform_error(result.transform @ T, np.eye(4), v)

    aligned = o3d.geometry.TriangleMesh(source)
    aligned.transform(result.transform)
    dists = cKDTree(v).query(np.asarray(aligned.vertices))[0]

    boxes = region_boxes(v, PROFILE)
    counts = {n: int(points_in_boxes(v, {n: b}).sum()) for n, b in boxes.items()}
    direction, nose, _ = find_nose_tip(v, config.UP_AXIS)
    colors = {"forehead": "tab:red", "right_ear_area": "tab:green", "left_ear_area": "tab:blue"}

    fig, ax = plt.subplots(1, 3, figsize=(15, 5.5))
    for a, (title, xi, yi) in zip(ax[:2], [("Side view (z horizontal, y up)", 2, 1),
                                           ("Front view (x horizontal, y up)", 0, 1)]):
        a.scatter(v[::4, xi], v[::4, yi], s=1, c="lightgray")
        for name, (lo, hi) in boxes.items():
            m = points_in_boxes(v, {name: (lo, hi)})
            a.scatter(v[m, xi][::2], v[m, yi][::2], s=2, c=colors.get(name, "k"), label=name)
        a.scatter(*nose[[xi, yi]], s=60, marker="*", c="gold", edgecolors="k", label="nose tip candidate")
        a.set_title(title); a.set_aspect("equal"); a.set_xlabel("mm"); a.set_ylabel("mm")
    ax[0].legend(loc="lower left", fontsize=7)

    sc = ax[2].scatter(v[::2, 2], v[::2, 1], s=2, c=dists[::2], cmap="viridis", vmin=0, vmax=1.0)
    ax[2].set_aspect("equal"); ax[2].set_title(
        f"Distance after ICP (mm)\nrot err {angle:.2f} deg, pt err {dist:.2f} mm")
    fig.colorbar(sc, ax=ax[2], shrink=0.7)
    fig.suptitle(f"Milestone 1: stable-region ICP | {path.name} | face direction {direction} | "
                 f"mesh scale {scale_of(path)}")
    fig.tight_layout()
    png = out / "m1_alignment.png"
    fig.savefig(png, dpi=130)
    plt.close(fig)

    summary = {
        "applied_rotation_deg": list(EULER_DEG),
        "applied_shift_mm": list(SHIFT_MM),
        "rotation_error_deg": round(angle, 4),
        "point_error_mm": round(dist, 4),
        "rmse_mm": round(result.rmse_mm, 4),
        "fitness": round(result.fitness, 4),
        "face_direction": direction,
        "stable_region_vertices": counts,
        "figure": str(png),
    }
    update_summary(out, path, target, "alignment", summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Alignment check figure for any prepared mesh.")
    ap.add_argument("mesh", nargs="?", help="prepared mesh (default: config.DEFAULT_MESH)")
    ap.add_argument("--out-dir", help="output folder (default: results/<mesh name>/)")
    args = ap.parse_args()
    s = run(args.mesh, args.out_dir)
    print("saved", s["figure"])
    print(f"rotation error {s['rotation_error_deg']:.3f} deg, mean point error "
          f"{s['point_error_mm']:.3f} mm, ICP rmse {s['rmse_mm']:.3f} mm, fitness {s['fitness']:.2f}")
    for name, n in s["stable_region_vertices"].items():
        print(name, "vertices:", n)


if __name__ == "__main__":
    main()
