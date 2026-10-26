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
from src.viewer import plotting as P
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

    scale = scale_of(path)
    n_valid = int(res.valid.sum())
    share_out, share_in = stats["frac_outward"], stats["frac_inward"]
    share_same = 1.0 - share_out - share_in

    fig = plt.figure(figsize=(16, 11.8))
    outer = fig.add_gridspec(2, 1, left=0.02, right=0.985, top=0.855, bottom=0.075,
                             hspace=0.16, height_ratios=[1.3, 1])
    # last column stays empty: room for the colour bar's tick labels and caption
    top = outer[0].subgridspec(1, 5, width_ratios=[1, 1, 1, 0.06, 0.25], wspace=0.05)
    bottom = outer[1].subgridspec(1, 3, wspace=0.05)
    axR, axF, axL = (fig.add_subplot(top[0, i]) for i in range(3))
    cax = fig.add_subplot(top[0, 3])
    axKey, axShare, axRead = (fig.add_subplot(bottom[0, i]) for i in range(3))

    P.figure_header(fig, "Step 2: where did the face change?",
                    "Each dot is a point on the second scan. Its colour shows how far that point has moved "
                    "compared with the first scan: red = bulged outward, blue = sank inward.")

    red, blue = "#b2182b", "#2166ac"
    both = np.vstack([p, v])
    # (view, title, callouts: list of (target point, text, color, text position, ha))
    # Short on purpose: in the front view the two callouts sit side by side.
    bump_txt = f"Added: {BUMP_MM:+g} mm\nFound: {bump_measured:+.1f} mm"
    dent_txt = f"Added: {DENT_MM:+g} mm\nFound: {dent_measured:+.1f} mm"
    panels = [
        (axR, "right", "Seen from the subject's right side",
         [(neg_x, bump_txt, red, (0.5, 0.99), "center")]),
        (axF, "front", "Seen from the front",
         [(neg_x, bump_txt, red, (0.01, 0.99), "left"),
          (pos_x, dent_txt, blue, (0.99, 0.99), "right")]),
        (axL, "left", "Seen from the subject's left side",
         [(pos_x, dent_txt, blue, (0.5, 0.99), "center")]),
    ]
    for ax, view, title, calls in panels:
        P.draw_points(ax, p, view, colors=colors, s=1.6)
        P.frame_view(ax, both, view, headroom=0.3)
        P.panel_title(ax, "", title)
        for target, text, col, pos, ha in calls:
            h, vv, _ = P.project(np.asarray([target]), view)
            P.callout(ax, text, (h[0], vv[0]), pos, color=col, ha=ha)

    sm = plt.cm.ScalarMappable(norm=plt.Normalize(-sat, sat), cmap=config.HEATMAP["colormap"])
    cb = fig.colorbar(sm, cax=cax)
    ticks = np.arange(-int(sat), int(sat) + 1)
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t:+d}" if t else "0" for t in ticks])
    cb.set_label(f"how far the surface moved (mm); stronger than {sat:g} mm shows as full colour",
                 fontsize=9.5)
    cax.text(0.5, 1.03, "bulged\nOUT", transform=cax.transAxes, ha="center", va="bottom",
             fontsize=9.5, fontweight="bold", color=red)
    cax.text(0.5, -0.03, "sank\nIN", transform=cax.transAxes, ha="center", va="top",
             fontsize=9.5, fontweight="bold", color=blue)

    P.text_panel(fig, axKey, "Did the program find what we added?", [
        "This is a test on a computer model. A change was added on purpose, so the right "
        "answer is known:",
        (f"{BUMP_MM:+g} mm swelling on the subject's right cheek  ->  found {bump_measured:+.2f} mm",
         dict(bold=True, color=red)),
        (f"{DENT_MM:+g} mm dent on the subject's left cheek  ->  found {dent_measured:+.2f} mm",
         dict(bold=True, color=blue)),
        f"Everywhere else nothing was changed, and the program reports a typical error of only "
        f"{background_mean_abs:.2f} mm there. Changes smaller than that cannot be trusted: "
        "it is the 'noise floor' of the method.",
    ])

    P.stat_rows(fig, axShare, "How much of the face changed?", [
        (blue, f"{share_in * 100:.1f}%", "of the points sank in by more than 1 mm"),
        ("0.85", f"{share_same * 100:.1f}%", "stayed within 1 mm: no real change"),
        (red, f"{share_out * 100:.1f}%", "bulged out by more than 1 mm"),
    ], note=f"Largest change found: {stats['max_outward_mm']:.1f} mm outward, "
            f"{stats['max_inward_mm']:.1f} mm inward.")

    P.text_panel(fig, axRead, "How to read the colours", [
        "Pale grey means no change. The deeper the red or blue, the bigger the change.",
        f"The faint pink and blue tint away from the marked spots is a small leftover alignment "
        f"error (typically {background_mean_abs:.2f} mm), not a real change.",
        ("Limits: a simulated change on a computer model, not a patient. Distances are measured "
         "to the nearest point of scan 1, which underestimates sideways movement."
         + (f" Millimetre sizes rely on an estimated model scale (x{scale:g})." if scale != 1.0 else ""),
         dict(color="0.35")),
    ])
    P.figure_footer(fig, f"Mesh: {path.name}   |   {n_valid:,} points compared")
    png = out / "m2_heatmap.png"
    fig.savefig(png, dpi=130)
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
