"""Turn a raw head/bust mesh (OBJ, PLY, STL...) into the working format of this project.

    face3d\\Scripts\\python.exe -m src.core.prepare_mesh data\\female_head.obj
    face3d\\Scripts\\python.exe -m src.core.prepare_mesh data\\x.obj --units cm --up +z --force

Output: data/<name>_mm.ply, which is what every other module assumes:
    * millimeters (units read from the file header or guessed from the size)
    * Y axis up, the face looking along +Z (right-handed, never mirrored)
    * one connected surface (eyeballs, teeth, stray pieces dropped)
    * triangles only, duplicates/degenerate faces removed, at most TARGET_TRIANGLES
    * centered on the middle of its bounding box

Each step is reported, and anything that looks doubtful is listed under WARNINGS.
Always confirm the result by eye:
    face3d\\Scripts\\python.exe -m src.viewer.view_mesh data\\<name>_mm.ply --regions --nose

Why the steps are in this order: units first (every later threshold is in mm), then
clean-up and part removal (so stray pieces do not distort orientation tests), then
orientation (needs the head-only part, found via the neck), then decimation.

Limits: orientation is a geometric guess (longest axis = up, wider end = shoulders,
most protruding mid-line point above the neck = nose). Meshes without shoulders, with
hats/hair buns, or lying on their side may be mis-detected; use --up / --face then.
Unit guessing without a header is a guess: pass --units when you know.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import open3d as o3d

import config
from src.core.alignment import region_boxes, points_in_boxes
from src.core.mesh_io import clean_mesh, mesh_stats
from src.core.orientation import (AXES, detect_face_direction, detect_up, face_confidence,
                                  find_neck_height, find_nose_tip)

# millimeters per unit
UNIT_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}
# order matters: "centimeters"/"millimeters" both contain "meters". Whole words only (\b): a plain "meter" in
# "parameters" or "diameter", or "inch" in "pinch", read a millimetre mesh as metres or inches (x1000 / x25.4)
_HEADER_WORDS = [(r"\bcentimet", "cm"), (r"\bmillimet", "mm"), (r"\binch", "in"), (r"\bmet(?:er|re)s?\b", "m")]


def read_units_hint(path):
    """Look for a units statement in the first lines of a text mesh file (Maya writes
    '# This file uses centimeters as units...'). Returns 'cm', 'mm', ... or None."""
    path = Path(path)
    if path.suffix.lower() not in (".obj", ".ply"):
        return None
    try:
        with open(path, "r", errors="ignore") as f:
            head = [next(f, "") for _ in range(15)]
    except OSError:
        return None
    for line in head:
        if line.lstrip().startswith(("#", "comment")):
            low = line.lower()
            for word, unit in _HEADER_WORDS:
                if re.search(word, low):
                    return unit
    return None


def guess_units(max_extent):
    """Guess units from the largest bounding-box side of a head/bust.

    A head with neck/shoulders is about 0.2-0.5 m tall, so: < 2 -> meters,
    2..100 -> centimeters, else millimeters. Inches (8-20) look like centimeters
    here, which is why a header or --units is better than this guess."""
    if max_extent < 2.0:
        return "m"
    if max_extent < 100.0:
        return "cm"
    return "mm"


def load_raw(path):
    """Read any mesh and return a triangle-only Open3D mesh with welded vertices.

    trimesh is used for reading because OBJ files store separate indices for
    position/uv/normal and often contain quads; trimesh triangulates and welds them,
    Open3D alone would leave seams (the same reason as in the early testing script).
    """
    import trimesh

    tm = trimesh.load(str(path), force="mesh", process=True)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(tm.vertices, dtype=float)),
        o3d.utility.Vector3iVector(np.asarray(tm.faces, dtype=np.int32)))
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise ValueError(f"{path} contains no triangles")
    return mesh


def _unit_vector(spec):
    """'+y' / '-z' / 'x' -> numpy unit vector."""
    spec = spec.lower().strip()
    sign = -1.0 if spec.startswith("-") else 1.0
    v = np.zeros(3)
    v[AXES.index(spec.lstrip("+-"))] = sign
    return v


def rotation_from_up_face(up, face):
    """Rotation matrix R (v_new = R @ v_old) sending `up` to +Y and `face` to +Z.

    Rows of R are the new X, Y, Z axes written in old coordinates:
    Y_new = up, Z_new = face, X_new = up x face. Because (X, Y, Z) built this way
    is right-handed, det(R) = +1: a pure rotation, never a mirror (a mirror would
    swap the subject's left and right).
    """
    up, face = np.asarray(up, float), np.asarray(face, float)
    if abs(up @ face) > 1e-9:
        raise ValueError("up and face must be perpendicular axes")
    return np.vstack([np.cross(up, face), up, face])


def _largest_component(mesh):
    """Keep only the biggest connected piece. Returns (mesh, n_pieces_before)."""
    labels, counts, _ = mesh.cluster_connected_triangles()
    labels, counts = np.asarray(labels), np.asarray(counts)
    mesh = o3d.geometry.TriangleMesh(mesh)
    mesh.remove_triangles_by_mask(labels != int(np.argmax(counts)))
    mesh.remove_unreferenced_vertices()
    return mesh, len(counts)


def prepare(mesh, units, up=None, face=None, keep_all_components=False):
    """Run the pipeline on an in-memory mesh. Returns (prepared_mesh, report dict).

    units: 'mm' | 'cm' | 'm' | 'in'.
    up / face: optional overrides like '+z' / '-y', written in the INPUT file's axes.
    """
    cfg = config.PREPARE
    warnings = []
    report = {"units": units, "unit_factor": UNIT_TO_MM[units]}

    mesh = o3d.geometry.TriangleMesh(mesh)
    mesh.scale(UNIT_TO_MM[units], center=(0.0, 0.0, 0.0))
    mesh = clean_mesh(mesh)
    report["triangles_in"] = len(mesh.triangles)

    # --- parts -------------------------------------------------------------
    if cfg["keep_largest_component_only"] and not keep_all_components:
        before = len(mesh.triangles)
        mesh, n_pieces = _largest_component(mesh)
        report["pieces_found"] = n_pieces
        report["triangles_dropped_as_extra_pieces"] = before - len(mesh.triangles)
    mesh.compute_vertex_normals()

    # --- orientation: up ---------------------------------------------------
    v = np.asarray(mesh.vertices)
    if up is None:
        up_spec, up_ratio = detect_up(v, search=cfg["neck_search_fraction"])
        report["up_ratio"] = up_ratio
        if up_ratio < 1.3:
            warnings.append(f"up direction is uncertain (confidence {up_ratio:.2f}); "
                            "pass --up to be sure")
    else:
        up_spec = up if up[0] in "+-" else "+" + up
    up_vec = _unit_vector(up_spec)
    report["up_in_input"] = up_spec

    # Temporary rotation putting up on +Y (face still arbitrary) so the neck can be
    # found along Y and the face test can be restricted to the head.
    arbitrary = np.roll(np.abs(up_vec), 1)          # an axis different from up
    R1 = rotation_from_up_face(up_vec, arbitrary)
    v1 = v @ R1.T

    neck_y = find_neck_height(v1, "y", search=cfg["neck_search_fraction"])
    head = v1[v1[:, 1] >= neck_y]
    report["neck_fraction_of_height"] = float((neck_y - v1[:, 1].min()) / np.ptp(v1[:, 1]))

    # --- orientation: face -------------------------------------------------
    if face is None:
        direction, nose_pt, scores = detect_face_direction(head, "y")
        margin = face_confidence(scores)
        report["face_margin"] = margin
        if margin < cfg["min_orientation_margin"]:
            warnings.append(f"face direction is uncertain (confidence {margin:.1f}, needs "
                            f"{cfg['min_orientation_margin']}); check with view_mesh --nose or pass --face")
        face_rot = _unit_vector(direction)               # in the R1 frame
        R2 = rotation_from_up_face([0.0, 1.0, 0.0], face_rot)
        R = R2 @ R1
        # Report in the INPUT file's axes: undo the temporary rotation R1.
        f_in = R1.T @ face_rot
        report["face_in_input"] = ("+" if f_in.sum() > 0 else "-") + AXES[int(np.argmax(np.abs(f_in)))]
    else:
        face_spec = face if face[0] in "+-" else "+" + face
        R = rotation_from_up_face(up_vec, _unit_vector(face_spec))
        report["face_in_input"] = face_spec
    assert np.isclose(np.linalg.det(R), 1.0), "orientation must be a pure rotation"

    mesh.rotate(R, center=(0.0, 0.0, 0.0))

    # --- decimation, centering ---------------------------------------------
    n_tri = len(mesh.triangles)
    if n_tri > config.TARGET_TRIANGLES:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=config.TARGET_TRIANGLES)
        mesh.remove_unreferenced_vertices()
        report["decimated_from"] = n_tri
    mesh.translate(-mesh.get_axis_aligned_bounding_box().get_center())
    mesh.compute_vertex_normals()

    # --- checks that it is usable by the rest of the project ----------------
    stats = mesh_stats(mesh)
    report["stats"] = stats
    lo, hi = config.QUALITY["min_vertex_spacing_mm"], config.QUALITY["max_vertex_spacing_mm_warn"]
    if not lo <= stats["approx_vertex_spacing_mm"] <= hi:
        warnings.append(f"vertex spacing {stats['approx_vertex_spacing_mm']:.2f} mm is outside "
                        f"the {lo}-{hi} mm range the quality check expects")

    verts = np.asarray(mesh.vertices)
    final_neck = find_neck_height(verts, "y", search=cfg["neck_search_fraction"])
    head_v = verts[verts[:, 1] >= final_neck]
    width = float(np.ptp(head_v[:, 0]))
    report["head_width_mm"] = width
    wlo, whi = cfg["typical_head_width_mm"]
    if not wlo <= width <= whi:
        warnings.append(f"head width {width:.0f} mm is outside the typical {wlo:.0f}-{whi:.0f} mm; "
                        "the units may be wrong (try --units)")

    profile = config.PROFILES[config.ACTIVE_PROFILE]
    crop_fraction = profile["head_crop"]["min_fraction"]
    if (profile["head_crop"].get("method") != "neck"
            and abs(report["neck_fraction_of_height"] - crop_fraction) > 0.1):
        warnings.append(f"the neck of this mesh is at {report['neck_fraction_of_height']:.2f} of its "
                        f"height, but head_crop.min_fraction in config.py is {crop_fraction} (tuned on "
                        "head_mm.ply): the stable regions may sit in the wrong place; check with "
                        "view_mesh --regions")
    counts = {name: int(points_in_boxes(verts, {name: box}).sum())
              for name, box in region_boxes(verts, profile).items()}
    report["stable_region_vertices"] = counts
    for name, c in counts.items():
        if c < config.ICP["min_region_points"]:
            warnings.append(f"stable region '{name}' has only {c} vertices "
                            f"(< {config.ICP['min_region_points']})")
    report["warnings"] = warnings
    return mesh, report


def save_check_figure(mesh, path, title=""):
    """Side and front view of the PREPARED mesh with the stable regions and the nose
    marked: a quick visual proof that up = Y, face = +Z, left/right not mirrored and
    the alignment regions sit on skull and ears. (The figure shows a face; results/
    is git-ignored.)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    v = np.asarray(mesh.vertices)
    _, nose, _ = find_nose_tip(v, "y", search=config.PREPARE["neck_search_fraction"])
    colors = {"forehead": "tab:red", "right_ear_area": "tab:green", "left_ear_area": "tab:blue"}
    boxes = region_boxes(v, config.PROFILES[config.ACTIVE_PROFILE])

    fig, ax = plt.subplots(1, 2, figsize=(10, 6))
    for a, (xi, name) in zip(ax, [(2, "side view (face on the right = +Z)"),
                                  (0, "front view (+X = subject's left, on the viewer's right)")]):
        a.scatter(v[::3, xi], v[::3, 1], s=1, c="lightgray")
        for rname, box in boxes.items():
            m = points_in_boxes(v, {rname: box})
            a.scatter(v[m, xi], v[m, 1], s=2, c=colors.get(rname, "k"), label=rname)
        a.scatter(nose[xi], nose[1], marker="*", s=130, c="gold", edgecolors="k", label="nose tip")
        a.set_aspect("equal"); a.set_title(name, fontsize=9); a.set_xlabel("mm"); a.set_ylabel("mm (Y up)")
    ax[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(title, fontsize=9)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def print_report(report, src, dst):
    s = report["stats"]
    print(f"input : {src}")
    print(f"output: {dst}")
    print(f"units : {report['units']} (x{report['unit_factor']:g} to mm)")
    if "pieces_found" in report:
        print(f"pieces: {report['pieces_found']} found, kept the largest "
              f"({report['triangles_dropped_as_extra_pieces']} triangles dropped)")
    print(f"up    : {report['up_in_input']} in the input file"
          + (f" (confidence {report['up_ratio']:.1f})" if "up_ratio" in report else " (given)"))
    print(f"face  : {report['face_in_input']} in the input file"
          + (f" (confidence {report['face_margin']:.1f})" if "face_margin" in report else " (given)"))
    print(f"neck  : at {report['neck_fraction_of_height']:.2f} of the height")
    if "decimated_from" in report:
        print(f"decimated {report['decimated_from']} -> {s['n_triangles']} triangles")
    print("size  : X,Y,Z = %.0f, %.0f, %.0f mm | %d vertices, %d triangles | spacing %.2f mm"
          % (*s["extent_mm"], s["n_vertices"], s["n_triangles"], s["approx_vertex_spacing_mm"]))
    print(f"head width above the neck: {report['head_width_mm']:.0f} mm")
    print("stable-region vertices:", report["stable_region_vertices"])
    if report["warnings"]:
        print("WARNINGS:")
        for w in report["warnings"]:
            print("  -", w)
    else:
        print("no warnings")


def main():
    ap = argparse.ArgumentParser(description="Prepare a head mesh for this project.")
    ap.add_argument("input", help="raw mesh (.obj, .ply, .stl, ...)")
    ap.add_argument("--out", help="output path (default: data/<name>_mm.ply)")
    ap.add_argument("--units", choices=["auto", *UNIT_TO_MM], default="auto",
                    help="units of the input (default: header hint, else guess from size)")
    ap.add_argument("--up", help="up axis of the input, e.g. +z (default: detect)")
    ap.add_argument("--face", help="direction the face looks in the input, e.g. -y (default: detect)")
    ap.add_argument("--keep-all-components", action="store_true",
                    help="do not drop small pieces such as eyeballs")
    ap.add_argument("--no-figure", action="store_true", help="do not save the check figure")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = ap.parse_args()

    src = Path(args.input)
    dst = Path(args.out) if args.out else config.DATA_DIR / f"{src.stem}_mm.ply"
    if dst.exists() and not args.force:
        raise SystemExit(f"{dst} already exists; choose --out or pass --force to overwrite")
    if dst.resolve() == src.resolve():
        raise SystemExit("output would overwrite the input file")

    raw = load_raw(src)
    units = args.units
    if units == "auto":
        hint = read_units_hint(src)
        if hint:
            units = hint
            print(f"units from the file header: {units}")
        else:
            units = guess_units(float(np.ptp(np.asarray(raw.vertices), axis=0).max()))
            print(f"no units in the file; GUESSED {units} from the size (pass --units to be sure)")

    mesh, report = prepare(raw, units, up=args.up, face=args.face,
                           keep_all_components=args.keep_all_components)
    dst.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(dst), mesh)
    print_report(report, src, dst)
    if not args.no_figure:
        fig_path = config.RESULTS_DIR / f"prepare_{dst.stem}.png"
        save_check_figure(mesh, fig_path, f"{src.name} -> {dst.name} (units {units})")
        print(f"check figure: {fig_path}")
    print(f"\nNext: face3d\\Scripts\\python.exe -m src.viewer.view_mesh {dst} --regions --nose")


if __name__ == "__main__":
    main()
