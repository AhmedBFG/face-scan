"""Save a figure showing where the stable regions lie and how well ICP recovers a
known motion. Run from the repo root:

    face3d\\Scripts\\python.exe -m src.viewer.alignment_figure

Left/middle: side and front views of the target with the stable regions colored
(check by eye that they sit on forehead and ear-level temples, not on air).
Right: per-vertex distance after alignment of a moved copy (should be ~0).
The figure shows a face, so results/ is git-ignored by default.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import config
from src.core.alignment import icp_align, region_boxes, points_in_boxes, transform_error
from src.core.mesh_io import clean_mesh, load_mesh
from src.core.orientation import detect_face_direction

PROFILE = config.PROFILES[config.ACTIVE_PROFILE]


def main():
    target = clean_mesh(load_mesh())
    v = np.asarray(target.vertices)

    # A known motion, deliberately larger than anything the tests use.
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", (12, -10, 8), degrees=True).as_matrix()
    T[:3, 3] = (12, -8, 10)
    source = o3d.geometry.TriangleMesh(target)
    source.transform(T)
    source.compute_vertex_normals()

    result = icp_align(source, target)
    angle, dist = transform_error(result.transform @ T, np.eye(4), v)

    aligned = o3d.geometry.TriangleMesh(source)
    aligned.transform(result.transform)
    dists = cKDTree(v).query(np.asarray(aligned.vertices))[0]

    boxes = region_boxes(v, PROFILE)
    direction, nose, _ = detect_face_direction(v, config.UP_AXIS)
    colors = {"forehead": "tab:red", "left_ear_area": "tab:green", "right_ear_area": "tab:blue"}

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
    fig.suptitle(f"Milestone 1: stable-region ICP | face direction {direction} | "
                 f"mesh scale {config.MESH_SCALE} (estimate)")
    fig.tight_layout()

    config.RESULTS_DIR.mkdir(exist_ok=True)
    out = config.RESULTS_DIR / "m1_alignment.png"
    fig.savefig(out, dpi=130)
    print("saved", out)
    print(f"rotation error {angle:.3f} deg, mean point error {dist:.3f} mm, "
          f"ICP rmse {result.rmse_mm:.3f} mm, fitness {result.fitness:.2f}")
    for name, (lo, hi) in boxes.items():
        print(name, "vertices:", int(points_in_boxes(v, {name: (lo, hi)}).sum()))


if __name__ == "__main__":
    main()
