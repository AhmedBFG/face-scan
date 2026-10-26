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
from src.viewer import plotting as P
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
    in_regions = points_in_boxes(v, boxes)

    applied_deg = float(np.degrees(Rotation.from_euler("xyz", EULER_DEG, degrees=True).magnitude()))
    applied_mm = float(np.linalg.norm(SHIFT_MM))
    scale = scale_of(path)

    before = np.asarray(source.vertices)          # the moved copy, not yet lined up
    after = np.asarray(aligned.vertices)
    both = np.vstack([v, before])                 # one common frame for the three top panels
    view = "left"

    fig = plt.figure(figsize=(16, 11.8))
    gs = fig.add_gridspec(2, 3, left=0.02, right=0.985, top=0.855, bottom=0.075,
                          hspace=0.2, wspace=0.05, height_ratios=[1.15, 1])
    axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))
    axD, axE, axF = (fig.add_subplot(gs[1, i]) for i in range(3))
    P.figure_header(fig, "Step 1: lining up two scans of the same head",
                    "Before two scans can be compared, they must sit in exactly the same position - "
                    "otherwise a small shift would look like a change in the face.")

    # 1: start
    P.draw_points(axA, v, view, color=P.GRAY)
    P.draw_points(axA, before, view, color=P.ORANGE, alpha=0.85)
    P.frame_view(axA, both, view)
    P.panel_title(axA, "1", "Start: the same head scanned twice, but scan 2 is turned and shifted")
    P.legend(axA, [(P.GRAY, "scan 1 (the reference)"), (P.ORANGE, "scan 2 (turned and shifted)")])

    # 2: what is used
    P.draw_points(axB, v, view, color=P.GRAY)
    P.draw_points(axB, v[in_regions], view, color=P.TEAL, s=2.2, zorder=3)
    P.frame_view(axB, both, view)
    P.panel_title(axB, "2", "The program lines up only on parts that should not change")
    h, vv, _ = P.project(v, view)
    names = list(boxes)
    fore = points_in_boxes(v, {"forehead": boxes["forehead"]})
    ear = points_in_boxes(v, {names[1]: boxes[names[1]]}) if len(names) > 1 else None
    # Short texts: the axes shrink to the head's width (equal aspect), so two callouts
    # side by side must each take well under half of it.
    P.callout(axB, "top and front\nof the skull", (h[fore].mean(), vv[fore].mean()),
              (0.99, 0.99), color=P.TEAL, ha="right")
    if ear is not None and ear.any():
        P.callout(axB, "by the ear\n(both sides)",
                  (h[ear].mean(), vv[ear].mean()), (0.01, 0.99), color=P.TEAL, ha="left")

    # 3: result
    P.draw_points(axC, v, view, color=P.GRAY)
    P.draw_points(axC, after, view, color=P.ORANGE, s=0.9, alpha=0.7)
    P.frame_view(axC, both, view)
    P.panel_title(axC, "3", "Result: the two scans now sit on top of each other")
    P.legend(axC, [(P.GRAY, "scan 1 (the reference)"), (P.ORANGE, "scan 2, after lining up")])

    # 4: leftover gap map
    gap_max = 1.0
    cmap = plt.cm.YlOrRd
    P.draw_points(axD, after, view, colors=cmap(np.clip(dists / gap_max, 0, 1)))
    P.frame_view(axD, v, view)
    P.panel_title(axD, "4", "How big is the gap that is left, at each point?")
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(0, gap_max), cmap=cmap)
    cb = fig.colorbar(sm, ax=axD, orientation="horizontal", fraction=0.045, pad=0.02, shrink=0.7)
    cb.set_label("gap in mm (pale = perfect match, red = 1 mm or more)", fontsize=9.5)

    # text boxes
    P.text_panel(fig, axE, "What you are looking at", [
        "A face scan is a 3D shape made of thousands of points. To see whether a face changed "
        "between two visits, the two scans first have to be laid exactly on top of each other, "
        "like two tracings on a light table.",
        f"To test this, scan 2 here is the very same head, artificially turned by about "
        f"{applied_deg:.0f} degrees and moved about {applied_mm:.0f} mm. The program has to find "
        "its own way back.",
        "It uses only the green parts in step 2: they hardly change when someone gains weight or "
        "swells. If it used the cheeks, the change we want to find would be hidden by the lining up.",
    ])
    P.text_panel(fig, axF, "The result in numbers", [
        (f"Lined up to within {dist:.2f} mm on average (a sheet of paper is about 0.1 mm thick).",
         dict(bold=True, color=P.TEAL)),
        f"Leftover turn: {angle:.2f} degrees, down from {applied_deg:.0f} degrees at the start.",
        "The gap grows toward the shoulders: a tiny leftover turn matters more the farther you "
        "are from the green parts (panel 4).",
        ("Limits: this tests a computer model moved against itself. Real scans also differ in "
         "noise, expression and hair, so real accuracy will be lower."
         + (f" Millimetre sizes rely on an estimated model scale (x{scale:g})." if scale != 1.0 else ""),
         dict(color="0.35")),
    ])
    P.figure_footer(fig, f"Mesh: {path.name}   |   facing direction found by the program: {direction}")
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
