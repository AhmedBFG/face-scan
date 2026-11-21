"""A simulated scan session: two separate scan FILES, made the way two real scans would be delivered.

    face3d\\Scripts\\python.exe -m src.synthetic.scan_session --preset "typical scanner"
    face3d\\Scripts\\python.exe -m src.synthetic.scan_session data\\head_mm.ply --preset "poor scanner" --seed 3

From one prepared head it writes data/sim_scans/sim_<head>_<preset>_<time>_A.ply (first visit) and _B.ply
(follow-up). The pipeline gets them as plain files, exactly as it would get two real scans, and is told
nothing: the hidden truth is in the .sim.json next to each file, which only the report's "simulated" note
and the window's truth panel read.

What makes it more like two real scans than the one-mesh demo (report.demo_later_scan):
  * different points: each scan is decimated to its own random share of the triangles, so no vertex is shared
  * noise of the chosen kind and size (config.SIM_SESSION presets = rows of the noise sweep), drawn separately
    for each scan; 'smooth' noise moves neighbouring points together
  * its own random head pose (a turn and a shift of the size config.SYNTHETIC allows)
  * for the "poor" preset a round hole in the chin area
  * scan B carries the hidden change: a swelling on the subject's right cheek and a dent on the left cheek
    (config.SIM_SESSION bump_mm / dent_mm), applied before the sampling and the noise.

Limits (they go into the report): everything is simulated from ONE head; the noise models are assumptions
(independent or one smooth length), not a measured scanner; both scans are of the same surface, so there is
no expression change, hair, or lighting; the noise floor that the window measures afterwards treats the first
scan as clean (the harness adds noise to one side only), which under-states the difference of two noisy scans
by up to a factor of about 1.4. A learning aid and a demo, not a measurement of any device or person.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

import config
from src.core.mesh_io import mesh_stats
from src.synthetic.bumps import apply_changes
from src.synthetic.harness import random_motion
from src.synthetic.sites import cheek_points, face_sites_with_notes
from src.viewer.runs import load_target


def _noise(points, sigma_mm, kind, rng):
    """Position noise (n x 3, mm) for this scan's own points, standard deviation sigma_mm: independent per
    point, or ('smooth') averaged over each point's nearest neighbours and scaled back to the same size,
    so that neighbouring points move together (same idea as Harness.noise, on this scan's points)."""
    white = rng.normal(0.0, 1.0, points.shape)
    if kind != "smooth":
        return white * sigma_mm
    k = min(int(config.SYNTHETIC["smoothing_neighbours"]), len(points))
    _, idx = cKDTree(points).query(points, k=k)
    wave = white[idx].mean(axis=1)
    return wave * (sigma_mm / wave.std())


def _keep_share(mesh, rng):
    """The share of the triangles one scan keeps: random within config.SIM_SESSION['keep_triangles'], but never
    so little that the points end up farther apart than 95% of the quality check's density warning (3 mm).
    Without this a head that already has 2.8 mm between points came out at 3.3 mm and a 'good scanner' got a
    WARN from the sampling alone (found by running 27 sessions). On such a head the share is close to 1."""
    lo, hi = config.SIM_SESSION["keep_triangles"]
    spacing = mesh_stats(mesh)["approx_vertex_spacing_mm"]
    lo = max(lo, min((spacing / (0.95 * config.QUALITY["max_vertex_spacing_mm_warn"])) ** 2, 0.97))
    return rng.uniform(lo, min(max(hi, lo + 0.02), 0.99))


def _scan(mesh, preset, rng, changes, hole_centre):
    """One simulated scan as a mesh: change, own sampling, own noise, optional hole, own pose."""
    scan = apply_changes(mesh, changes) if changes else o3d.geometry.TriangleMesh(mesh)
    # a tiny random jitter first: decimation is deterministic, so two scans of nearly the same surface would
    # otherwise keep nearly the same points when little is removed (coarse heads)
    v0 = np.asarray(scan.vertices)
    scan.vertices = o3d.utility.Vector3dVector(v0 + rng.normal(0.0, 0.05, v0.shape))
    keep = _keep_share(mesh, rng)
    scan = scan.simplify_quadric_decimation(target_number_of_triangles=int(len(scan.triangles) * keep))
    v = np.asarray(scan.vertices)
    scan.vertices = o3d.utility.Vector3dVector(v + _noise(v, preset["noise_mm"], preset["noise_kind"], rng))
    if preset["hole_radius_mm"] > 0:
        pts, tri = np.asarray(scan.vertices), np.asarray(scan.triangles)
        gone = np.linalg.norm(pts[tri].mean(axis=1) - hole_centre, axis=1) < preset["hole_radius_mm"]
        scan.triangles = o3d.utility.Vector3iVector(tri[~gone])
        scan.remove_unreferenced_vertices()
    scan.transform(random_motion(rng, config.SYNTHETIC))
    scan.compute_vertex_normals()
    return scan


def make_session(mesh, preset, name="head", seed=None, out_dir=None):
    """Write the two scan files and return what happened as a dict (also saved as .sim.json next to each):
    preset, noise_mm, noise_kind, hole_radius_mm, bump_mm, dent_mm, first, second, points [A, B],
    triangles [A, B], source, seed."""
    cfg = config.SIM_SESSION
    if preset not in cfg["presets"]:
        raise ValueError(f"unknown scanner {preset!r}: choose one of {', '.join(cfg['presets'])}")
    p = cfg["presets"][preset]
    seed = int(time.time() * 1000) % 2**31 if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    v = np.asarray(mesh.vertices)
    right, left, _ = cheek_points(v, config.UP_AXIS)
    sites, _, _ = face_sites_with_notes(v, config.UP_AXIS)
    chin = next(pt for n, pt in sites.items() if n.startswith("chin"))
    radius = config.SYNTHETIC["bump_radius_mm"]
    change = [(right, radius, cfg["bump_mm"]), (left, radius, cfg["dent_mm"])]
    first = _scan(mesh, p, rng, [], chin)
    second = _scan(mesh, p, rng, change, chin)

    out = Path(out_dir or cfg["dir"])
    out.mkdir(parents=True, exist_ok=True)
    stem = f"sim_{name}_{preset.split()[0]}_{time.strftime('%H%M%S')}"
    files = []
    for tag, scan in (("A", first), ("B", second)):
        path, n = out / f"{stem}_{tag}.ply", 1
        while path.exists():                       # never overwrite an earlier session
            path, n = out / f"{stem}_{tag}{n}.ply", n + 1
        o3d.io.write_triangle_mesh(str(path), scan)
        files.append(path)
    truth = {"preset": preset, "noise_mm": p["noise_mm"], "noise_kind": p["noise_kind"],
             "hole_radius_mm": p["hole_radius_mm"], "bump_mm": cfg["bump_mm"], "dent_mm": cfg["dent_mm"],
             "first": str(files[0]), "second": str(files[1]), "source": name, "seed": seed,
             "points": [len(first.vertices), len(second.vertices)],
             "triangles": [len(first.triangles), len(second.triangles)]}
    for f in files:
        f.with_suffix(".sim.json").write_text(json.dumps(truth, indent=2))
    return truth


def main():
    ap = argparse.ArgumentParser(description="Make two simulated scan files from one prepared head.")
    ap.add_argument("mesh", nargs="?", help="prepared head (default: config.DEFAULT_MESH)")
    ap.add_argument("--preset", default=config.SIM_SESSION["default"], choices=list(config.SIM_SESSION["presets"]))
    ap.add_argument("--seed", type=int, help="fixed random seed (default: different every time)")
    args = ap.parse_args()
    mesh, path = load_target(args.mesh)
    truth = make_session(mesh, args.preset, name=path.stem.removesuffix("_mm"), seed=args.seed)
    print("SESSION " + json.dumps(truth))              # the window reads this line


if __name__ == "__main__":
    main()
