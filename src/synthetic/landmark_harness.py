"""Landmark harness (milestone 4): how reliable are landmark distances?

Landmarks are the detector's best guess of anatomical points, so the same face measured twice does not
give exactly the same distances. Two experiments on one reference mesh, both with the simulated sensor
noise and random rigid motion of the bump harness (config SYNTHETIC):

  landmark_repeatability   measure the SAME face many times. The spread of each metric is its landmark
                           NOISE FLOOR: a difference between two real scans smaller than that cannot be
                           told from detector jitter.
  mouth_stretch_check      move both mouth corners outward by a known amount and see whether the
                           mouth width follows (size error), and whether the other metrics stay put.

Limits (for the report): the noise is simulated and independent per vertex; the same mesh is both
reference and base of every scan, so real scans (expression, hair, different sampling) will jitter more;
only head poses within the simulated motion (about 10 degrees) were tried.
"""

import numpy as np
import open3d as o3d

import config
from src.metrics.landmarks import LandmarkError, landmark_metrics
from src.synthetic.harness import random_motion


def _scan_metrics(detector, mesh, rng):
    """Landmark metrics of one simulated scan of `mesh` (sensor noise, then a random rigid motion)."""
    scan = o3d.geometry.TriangleMesh(mesh)
    v = np.asarray(scan.vertices)
    scan.vertices = o3d.utility.Vector3dVector(v + rng.normal(0.0, config.SYNTHETIC["sensor_noise_mm"], v.shape))
    scan.transform(random_motion(rng, config.SYNTHETIC))
    return landmark_metrics(detector.detect(scan).points)


def _measure_many(detector, mesh, seeds):
    """{metric: array over the scans that worked}, and how many scans failed (no face found, ...)."""
    rows, failures = [], 0
    for s in seeds:
        try:
            rows.append(_scan_metrics(detector, mesh, np.random.default_rng(s)))
        except LandmarkError:
            failures += 1
    if not rows:
        raise LandmarkError("no scan could be measured (the detector found no face in any of them)")
    return {m: np.array([r[m] for r in rows]) for m in rows[0]}, failures


def landmark_repeatability(detector, mesh, n_repeats=None, seed=None):
    """Measure the same face `n_repeats` times. Returns a dict with
    reference     metrics of the mesh as it is (no noise, no motion)
    repeats       {metric: array of the repeated measurements}
    mean, std_mm  per metric; noise_floor_mm = the largest deviation from the mean (like the bump harness)
    usable        per metric: noise floor within config max_usable_noise_mm (else a change of that
                  size cannot be told from detector jitter on this mesh)
    n_ok, failures  scans that worked / that found no face."""
    n = config.LANDMARKS["harness"]["repeats"] if n_repeats is None else n_repeats
    seeds = np.random.SeedSequence(config.SYNTHETIC["random_seed"] if seed is None else seed).spawn(n)
    reference = landmark_metrics(detector.detect(mesh).points)
    repeats, failures = _measure_many(detector, mesh, seeds)
    mean = {m: float(a.mean()) for m, a in repeats.items()}
    floor = {m: float(np.abs(a - mean[m]).max()) for m, a in repeats.items()}
    limit = config.LANDMARKS["harness"]["max_usable_noise_mm"]
    return {
        "reference": reference,
        "repeats": repeats,
        "mean": mean,
        "std_mm": {m: float(a.std()) for m, a in repeats.items()},
        "noise_floor_mm": floor,
        "usable": {m: bool(f <= limit) for m, f in floor.items()},
        "n_ok": len(next(iter(repeats.values()))),
        "failures": failures,
    }


def stretch_mouth(mesh, points, shift_mm, radius_mm):
    """Copy of `mesh` with both mouth corners moved outward along x by up to `shift_mm`.

    Around each corner landmark the vertices move with a smooth cosine weight (full shift at the corner,
    zero at radius_mm), the subject's right corner towards -X and the left one towards +X, so the mouth
    width grows by about 2 x shift_mm. Only x changes; everything farther than radius_mm stays."""
    out = o3d.geometry.TriangleMesh(mesh)
    v0 = np.asarray(mesh.vertices)
    v = v0.copy()
    for corner, sign in (("mouth_right", -1.0), ("mouth_left", +1.0)):
        d = np.linalg.norm(v0 - points[corner], axis=1)
        weight = np.where(d < radius_mm, 0.5 * (1.0 + np.cos(np.pi * np.minimum(d, radius_mm) / radius_mm)), 0.0)
        v[:, 0] += sign * shift_mm * weight
    out.vertices = o3d.utility.Vector3dVector(v)
    out.compute_vertex_normals()
    return out


def mouth_stretch_check(detector, mesh, shifts_mm=None, repeats=None, seed=None):
    """For each stretch size: {expected_change_mm, mouth_width_change_mm, mouth_width_std_mm,
    other_change_mm: {metric: change}}. The change is the mean over `repeats` scans of the stretched
    mouth minus the mean over `repeats` scans of the unchanged mouth (independent noise and motion for
    every scan, like two real scans)."""
    h = config.LANDMARKS["harness"]
    shifts = h["stretch_shifts_mm"] if shifts_mm is None else shifts_mm
    if any(s <= 0 for s in shifts):                              # the response is change / (2 x shift)
        raise ValueError("stretch sizes must be positive")
    n = h["stretch_repeats"] if repeats is None else repeats
    seeds = np.random.SeedSequence(config.SYNTHETIC["random_seed"] if seed is None else seed).spawn(
        n * (len(shifts) + 1))
    corners = detector.detect(mesh).points                     # where the corners are on the unchanged mesh
    base, _ = _measure_many(detector, mesh, seeds[:n])
    out = {}
    for i, shift in enumerate(shifts):
        stretched = stretch_mouth(mesh, corners, shift, h["stretch_radius_mm"])
        rows, _ = _measure_many(detector, stretched, seeds[(i + 1) * n:(i + 2) * n])
        change = {m: float(rows[m].mean() - base[m].mean()) for m in rows}
        out[float(shift)] = {
            "expected_change_mm": 2.0 * shift,
            "mouth_width_change_mm": change["mouth_width"],
            "response_fraction": change["mouth_width"] / (2.0 * shift),   # 1.0 = the detector follows fully
            "mouth_width_std_mm": float(rows["mouth_width"].std()),
            "other_change_mm": {m: c for m, c in change.items() if m != "mouth_width"},
        }
    return out
