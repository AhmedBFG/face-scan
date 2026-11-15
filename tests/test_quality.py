"""Milestone 5 tests: rule-based scan quality check (holes, noise, point density, alignment residual).

All on synthetic spheres with a known defect, so no private mesh is needed: a clean sphere must pass,
and each defect must move exactly its own check to warn or fail.
"""

import numpy as np
import open3d as o3d
import pytest

import config
from src.ai.quality import check_alignment, check_scan, hole_report, overall_verdict, roughness_mm

RADIUS = 80.0                                                    # mm, about a head


def sphere(resolution=100):
    """~2 mm vertex spacing at the default resolution, like a prepared mesh."""
    s = o3d.geometry.TriangleMesh.create_sphere(radius=RADIUS, resolution=resolution)
    s.compute_vertex_normals()
    return s


def with_hole(mesh, radius_mm, centre=(RADIUS, 0.0, 0.0)):
    """Copy of `mesh` without the triangles within radius_mm of `centre`."""
    v, t = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    keep = np.linalg.norm(v[t].mean(axis=1) - np.asarray(centre), axis=1) > radius_mm
    out = o3d.geometry.TriangleMesh(mesh)
    out.triangles = o3d.utility.Vector3iVector(t[keep])
    out.remove_unreferenced_vertices()
    out.compute_vertex_normals()
    return out


def with_noise(mesh, sigma_mm, seed=0):
    out = o3d.geometry.TriangleMesh(mesh)
    v = np.asarray(mesh.vertices)
    out.vertices = o3d.utility.Vector3dVector(v + np.random.default_rng(seed).normal(0.0, sigma_mm, v.shape))
    out.compute_vertex_normals()
    return out


def verdicts(mesh):
    return {c["name"]: c["verdict"] for c in check_scan(mesh)}


def test_a_clean_sphere_passes_every_check():
    checks = check_scan(sphere(), scan="first scan")
    assert {c["name"] for c in checks} == {"holes", "noise", "point density"}
    assert all(c["verdict"] == "pass" for c in checks), checks
    assert all(c["scan"] == "first scan" and c["reason"] for c in checks)       # every verdict has a reason
    assert overall_verdict(checks) == "pass"


# ---- holes ---------------------------------------------------------------------------------------
def test_hole_area_is_measured():
    """A 30 mm wide hole: its area must come out near that of a 30 mm disc (pi * 15^2 = 707 mm2)."""
    rep = hole_report(with_hole(sphere(), 15.0))
    assert rep["n_holes"] == 1
    assert rep["hole_area_mm2"] == pytest.approx(np.pi * 15.0 ** 2, rel=0.25)
    assert rep["largest_hole_mm"] == pytest.approx(30.0, rel=0.15)             # equivalent diameter


def test_a_small_hole_warns_and_a_big_one_fails():
    assert verdicts(with_hole(sphere(), 12.0))["holes"] == "warn"               # ~0.5 % of the surface
    assert verdicts(with_hole(sphere(), 40.0))["holes"] == "fail"               # ~6 %
    # only the holes check reacts
    assert verdicts(with_hole(sphere(), 40.0))["noise"] == "pass"


def test_the_edge_where_the_scan_ends_is_not_a_hole():
    """Half a sphere is open along a 500 mm circle, like a bust that ends at the shoulders."""
    half = sphere().crop(o3d.geometry.AxisAlignedBoundingBox((-100, 0, -100), (100, 100, 100)))
    half.compute_vertex_normals()
    rep = hole_report(half)
    assert rep["n_holes"] == 0 and rep["scan_edge_mm"] == pytest.approx(2 * np.pi * RADIUS, rel=0.05)
    holes = next(c for c in check_scan(half) if c["name"] == "holes")
    assert holes["verdict"] == "pass" and "edge" in holes["reason"]
    # a hole in that open half still counts
    assert verdicts(with_hole(half, 12.0, centre=(0.0, RADIUS, 0.0)))["holes"] == "warn"


# ---- noise ---------------------------------------------------------------------------------------
def test_roughness_follows_the_added_noise():
    clean = roughness_mm(sphere())
    assert clean < 0.05
    k = config.QUALITY["roughness_per_noise_mm"]
    for sigma in (0.3, 0.6, 1.0):
        assert roughness_mm(with_noise(sphere(), sigma)) / k == pytest.approx(sigma, rel=0.15)


def test_noise_warns_then_fails():
    assert verdicts(with_noise(sphere(), 0.3))["noise"] == "pass"               # what the harness assumed
    assert verdicts(with_noise(sphere(), 0.6))["noise"] == "warn"
    assert verdicts(with_noise(sphere(), 1.5))["noise"] == "fail"


# ---- point density -------------------------------------------------------------------------------
def test_a_coarse_mesh_warns_then_fails():
    assert verdicts(sphere(40))["point density"] == "warn"                      # ~5 mm spacing
    assert verdicts(sphere(25))["point density"] == "fail"                      # ~8 mm


def test_a_very_dense_mesh_only_warns():
    tiny = o3d.geometry.TriangleMesh.create_sphere(radius=5.0, resolution=100)  # ~0.13 mm spacing
    tiny.compute_vertex_normals()
    assert verdicts(tiny)["point density"] == "warn"


# ---- alignment -----------------------------------------------------------------------------------
def test_alignment_residual_levels():
    assert check_alignment(rmse_mm=0.3)["verdict"] == "pass"
    assert check_alignment(rmse_mm=1.5)["verdict"] == "warn"
    assert check_alignment(rmse_mm=3.0)["verdict"] == "fail"


def test_the_alignment_alarm_becomes_a_fail_with_its_reason():
    """icp_align raises instead of returning a bad alignment; the check must report that as a fail."""
    c = check_alignment(error=ValueError("alignment failed: residual 4.10 mm, fitness 0.40"))
    assert c["verdict"] == "fail" and "residual 4.10 mm" in c["reason"] and c["value"] is None


def test_overall_verdict_is_the_worst_one():
    p, w, f = ({"verdict": v} for v in ("pass", "warn", "fail"))
    assert overall_verdict([p, p]) == "pass"
    assert overall_verdict([p, w, p]) == "warn"
    assert overall_verdict([w, f, p]) == "fail"
