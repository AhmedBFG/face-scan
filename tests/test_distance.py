"""Milestone 2 tests: the signed distance has the right size AND the right sign.

Order of trust: (1) analytic sphere cases where the answer is known exactly,
(2) uniform shell shifts on the real head, (3) a localized bump through the whole
align -> distance pipeline. Positive = compared surface outward of the reference.
"""

import numpy as np
import open3d as o3d
import pytest
from scipy.spatial.transform import Rotation

import config
from src.core.alignment import icp_align
from src.core.distance import colorize_mesh, distance_colors, signed_distance
from src.core.mesh_io import clean_mesh, load_mesh
from src.ai.numbers import volume_line
from src.metrics.surface_stats import REST, distance_stats, region_change, region_labels, vertex_areas


def sphere(radius):
    m = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=60)
    m.compute_vertex_normals()
    return m


def offset_along_normals(mesh, amount_mm):
    """Move each vertex along its own normal by amount_mm (scalar or per-vertex array)."""
    m = o3d.geometry.TriangleMesh(mesh)
    m.compute_vertex_normals()
    amount = np.broadcast_to(np.asarray(amount_mm, dtype=float), (len(m.vertices),))
    v = np.asarray(m.vertices) + np.asarray(m.vertex_normals) * amount[:, None]
    m.vertices = o3d.utility.Vector3dVector(v)
    m.compute_vertex_normals()
    return m


@pytest.fixture(scope="module")
def head():
    return clean_mesh(load_mesh())


# ---- (1) analytic ----------------------------------------------------------
def test_sphere_outward_is_positive():
    r = signed_distance(sphere(52.0), sphere(50.0))
    assert np.nanmedian(r.signed_mm) == pytest.approx(2.0, abs=0.05)
    assert (r.signed_mm > 0).all()


def test_sphere_inward_is_negative():
    r = signed_distance(sphere(48.0), sphere(50.0))
    assert np.nanmedian(r.signed_mm) == pytest.approx(-2.0, abs=0.05)
    assert (r.signed_mm < 0).all()


def test_identical_meshes_give_zero():
    r = signed_distance(sphere(50.0), sphere(50.0))
    assert np.abs(r.signed_mm).max() < 1e-3


def test_flipped_winding_of_reference_does_not_flip_the_sign():
    """The sign must not depend on how the reference triangles happen to be wound."""
    ref = sphere(50.0)
    flipped = o3d.geometry.TriangleMesh(ref)
    flipped.triangles = o3d.utility.Vector3iVector(np.asarray(ref.triangles)[:, ::-1])
    flipped.compute_vertex_normals()
    r = signed_distance(sphere(52.0), flipped)
    assert np.nanmedian(r.signed_mm) == pytest.approx(2.0, abs=0.05)


def test_far_vertices_are_marked_invalid():
    r = signed_distance(sphere(80.0), sphere(50.0), max_valid_mm=15.0)
    assert not r.valid.any() and np.isnan(r.signed_mm).all()


# ---- (2) uniform shell on the real head ------------------------------------
@pytest.mark.parametrize("amount", [+2.0, -2.0])
def test_uniform_shell_shift_on_head(head, amount):
    r = signed_distance(offset_along_normals(head, amount), head)
    med = np.nanmedian(r.signed_mm)
    assert med == pytest.approx(amount, abs=0.15)
    # the sign must agree almost everywhere (a few vertices at creases may flicker)
    assert (np.sign(r.signed_mm[r.valid]) == np.sign(amount)).mean() > 0.97


# ---- (3) localized bump through the pipeline -------------------------------
def bump_amounts(mesh, centre, radius_mm, height_mm):
    """Smooth cosine bump: `height_mm` at the centre, 0 at radius_mm."""
    d = np.linalg.norm(np.asarray(mesh.vertices) - centre, axis=1)
    return np.where(d < radius_mm, height_mm * 0.5 * (1 + np.cos(np.pi * d / radius_mm)), 0.0), d


@pytest.mark.parametrize("height", [3.0, -3.0])
def test_bump_found_with_right_sign_after_alignment(head, height):
    """Add a bump on the cheek, move the scan rigidly, align, measure."""
    v = np.asarray(head.vertices)
    nose = v[np.argmax(v[:, 2])]
    centre = nose + np.array([-45.0, -10.0, -40.0])  # -x cheek (subject right), away from the stable regions
    centre = v[np.argmin(np.linalg.norm(v - centre, axis=1))]  # snap onto the surface

    amounts, d = bump_amounts(head, centre, 20.0, height)
    changed = offset_along_normals(head, amounts)

    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", (7, -5, 6), degrees=True).as_matrix()
    T[:3, 3] = (6, -4, 5)
    moved = o3d.geometry.TriangleMesh(changed)
    moved.transform(T)
    moved.compute_vertex_normals()

    result = icp_align(moved, head)
    aligned = o3d.geometry.TriangleMesh(moved)
    aligned.transform(result.transform)

    r = signed_distance(aligned, head)
    near = d < 3.0
    assert np.nanmean(r.signed_mm[near]) == pytest.approx(height, abs=0.8)
    far = d > 40.0
    assert np.nanmean(np.abs(r.signed_mm[far])) < 0.7, "away from the bump should be ~0"


# ---- colors and stats ------------------------------------------------------
def test_colors_symmetric_and_neutral_at_zero():
    c = distance_colors(np.array([-5.0, 0.0, 5.0, np.nan]), saturation_mm=3.0)
    assert c[0][2] > c[0][0], "inward should be blue"
    assert c[2][0] > c[2][2], "outward should be red"
    assert np.allclose(c[1][0], c[1][2], atol=0.1), "zero should be neutral"
    assert np.allclose(c[3], (0.7, 0.7, 0.7)), "invalid should be gray"
    c2 = distance_colors(np.array([-3.0, 3.0, -10.0, 10.0]), saturation_mm=3.0)
    assert np.allclose(c2[0], c2[2]) and np.allclose(c2[1], c2[3]), "saturates at the cap"


def test_colorize_mesh_sets_vertex_colors():
    ref = sphere(50.0)
    r = signed_distance(sphere(52.0), ref)
    m = colorize_mesh(sphere(52.0), r)
    assert len(m.vertex_colors) == len(m.vertices)


def test_stats_values():
    s = distance_stats(np.array([1.0, -1.0, 2.0, np.nan]))
    assert s["valid_fraction"] == pytest.approx(0.75)
    assert s["mean_mm"] == pytest.approx(2 / 3)
    assert s["max_outward_mm"] == 2.0 and s["max_inward_mm"] == 1.0
    assert s["frac_outward"] == pytest.approx(2 / 3)


def test_vertex_areas_add_up_to_the_surface():
    """A 10 x 10 mm square of two triangles: 100 mm2 in total, the shared corners carry two thirds each."""
    v = np.array([[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]], float)
    a = vertex_areas(v, np.array([[0, 1, 2], [0, 2, 3]]))
    assert a.sum() == pytest.approx(100.0) and a[0] == pytest.approx(100 / 3) and a[1] == pytest.approx(50 / 3)
    assert vertex_areas(np.asarray(sphere(50).vertices), np.asarray(sphere(50).triangles)).sum() == \
        pytest.approx(4 * np.pi * 50 ** 2, rel=0.01)


def test_regions_take_the_nearest_centre_and_volume_counts_only_above_the_floor():
    v = np.array([[0, 0, 0], [1, 0, 0], [9, 0, 0], [100, 0, 0]], float)
    labels = region_labels(v, {"a": [0, 0, 0], "b": [10, 0, 0]}, reach_mm=20)
    assert list(labels) == ["a", "a", "b", REST]                                    # too far from both: the rest
    d, area = np.array([2.0, 0.3, -1.0, 5.0]), np.full(4, 500.0)                       # 500 mm2 per vertex
    a, b, rest = region_change(d, area, labels, floor_mm=0.5)
    assert a["region"] == "a" and a["outward_ml"] == 1.0 and a["inward_ml"] == 0.0     # 2 mm x 500 mm2 = 1 ml; 0.3 is noise
    assert str(a["inward_ml"]) == "0.0"                                                # not -0.0 (printed "-0.00 ml")
    assert a["area_cm2"] == 10.0 and a["changed_area_cm2"] == 5.0 and a["peak_outward_mm"] == 2.0
    assert b["inward_ml"] == 0.5 and b["peak_inward_mm"] == 1.0 and rest["region"] == REST
    unknown = region_change(d, area, labels)                                           # no floor: no volume
    assert unknown[0]["outward_ml"] is None and unknown[0]["peak_outward_mm"] == 2.0


def test_volume_line_names_the_changed_regions_largest_first():
    rows = [{"region": "chin", "outward_ml": 0.0, "inward_ml": 0.3},
            {"region": "right cheek", "outward_ml": 0.84, "inward_ml": 0.0},
            {"region": "nose", "outward_ml": 0.0, "inward_ml": 0.0}]
    assert volume_line(rows) == "Volume above the noise floor: right cheek 0.84 ml out; chin 0.30 ml in."
    assert volume_line(rows[2:]) == "No region changed by more than the noise floor."
    assert volume_line([{"region": "x", "outward_ml": None, "inward_ml": None}]) == "" == volume_line(None)


@pytest.mark.parametrize("shift", [(0, 0, 0), (0, -300, 0), (0, 300, 0), (400, 400, 400)])
def test_sign_does_not_depend_on_where_an_open_mesh_sits(shift):
    """The orientation check sums over the surface around the origin, which for an OPEN mesh
    (a scan cut at the neck) depends on where the mesh sits: far from the origin it flipped,
    and a swelling then showed up blue. A hemisphere is open and has a known answer."""
    sph = sphere(50.0)
    keep = np.where(np.asarray(sph.vertices)[:, 1] >= 0)[0]
    ref = sph.select_by_index(keep)
    comp = offset_along_normals(ref, 2.0)
    ref.translate(shift)
    comp.translate(shift)
    r = signed_distance(comp, ref)
    assert np.nanmedian(r.signed_mm) == pytest.approx(2.0, abs=0.1)
    assert (r.signed_mm > 0).mean() > 0.99
