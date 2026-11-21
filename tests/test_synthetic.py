"""Milestone 3 tests: bumps, sites, and the validation harness.

The harness is tested on a thinned head (fast) with the same pipeline as in real use.
Tolerances are generous on purpose: they guard against gross errors (wrong sign, bump
not found, noise floor exploding), not against small statistical wobble.
"""

import numpy as np
import open3d as o3d
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import config
from src.core.mesh_io import clean_mesh, load_mesh
from src.synthetic.bumps import apply_changes, bump_shape, smooth_bump
from src.synthetic.harness import Harness
from src.core.alignment import head_box
from src.synthetic.sites import face_sites, face_sites_with_notes, find_chin


@pytest.fixture(scope="module")
def head():
    mesh = clean_mesh(load_mesh()).simplify_quadric_decimation(30_000)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


@pytest.fixture(scope="module")
def sites(head):
    return face_sites(np.asarray(head.vertices))


@pytest.fixture(scope="module")
def harness(head):
    return Harness(head)


# ---- bumps -------------------------------------------------------------------
def test_bump_shape_profile():
    r = np.array([0.0, 10.0, 20.0, 35.0])
    assert bump_shape(r, 20.0) == pytest.approx([1.0, 0.5, 0.0, 0.0])


def test_apply_changes_moves_along_normals_by_the_bump_height(head):
    v = np.asarray(head.vertices)
    centre = v[1000]
    out = apply_changes(head, [(centre, 20.0, 3.0)])
    moved = np.linalg.norm(np.asarray(out.vertices) - v, axis=1)
    d = np.linalg.norm(v - centre, axis=1)
    assert moved.max() == pytest.approx(3.0, abs=1e-6)
    assert moved[d >= 20.0].max() == pytest.approx(0.0, abs=1e-9)
    assert moved[1000] == pytest.approx(3.0)
    # negative height = dent, input untouched
    dent = apply_changes(head, [(centre, 20.0, -3.0)])
    assert np.allclose(np.asarray(head.vertices), v)
    assert np.allclose(np.asarray(dent.vertices) - v, -(np.asarray(out.vertices) - v), atol=1e-9)


def test_overlapping_bumps_add_up():
    v = np.zeros((1, 3))
    two = smooth_bump(v, v[0], 10.0, 1.0) + smooth_bump(v, v[0], 10.0, 2.0)
    assert two[0] == pytest.approx(3.0)


# ---- sites -------------------------------------------------------------------
def test_sites_are_on_the_surface_and_sensible(head, sites):
    pts, in_stable = sites
    v = np.asarray(head.vertices)
    assert set(pts) == {"right cheek", "left cheek", "chin", "top of head (stable area)"}
    for p in pts.values():
        assert np.linalg.norm(v - p, axis=1).min() == pytest.approx(0.0, abs=1e-9)
    nose_y = v[np.argmax(v[:, 2])][1]
    assert pts["right cheek"][0] < 0 < pts["left cheek"][0]
    assert abs(pts["chin"][0]) < 0.1 * np.abs(v[:, 0]).max()          # on the mid-line
    assert pts["chin"][1] < nose_y - 10                                # clearly below the nose
    assert pts["top of head (stable area)"][1] > nose_y                   # above the nose
    assert in_stable["top of head (stable area)"] is True
    assert not any(in_stable[k] for k in ("right cheek", "left cheek", "chin"))


# ---- smoothing ---------------------------------------------------------------
def test_smoothing_keeps_constants_and_skips_nan(harness):
    n = len(harness.v)
    assert harness.smooth(np.full(n, 2.5)) == pytest.approx(np.full(n, 2.5))
    field = np.full(n, 1.0)
    field[::7] = np.nan
    assert harness.smooth(field) == pytest.approx(np.full(n, 1.0))


def test_evaluated_area_keeps_every_site_and_drops_the_shoulders(harness, sites):
    v = harness.v
    pts, _ = sites
    for name, p in pts.items():
        assert harness.head[int(np.argmin(np.linalg.norm(v - p, axis=1)))], f"{name} outside the evaluated area"
    assert 0.3 < harness.head.mean() < 0.98
    y = v[:, 1]
    lowest_kept = y[harness.head].min()
    assert (y < lowest_kept).any(), "something below the evaluated area must exist (shoulders)"
    assert not harness.head[y < lowest_kept - 1e-9].any()


# ---- the experiment ----------------------------------------------------------
def run_small(harness, sites, heights, seed=7):
    pts, st = sites
    return harness.run({"right cheek": pts["right cheek"]}, st, heights=heights, trials=1,
                       noise_repeats=2, seed=seed)


def test_bump_is_found_with_right_size_place_and_sign(harness, sites):
    for h in (3.0, -3.0):
        res = run_small(harness, sites, [h])
        t = res.trials[0]
        assert t.found_height_mm == pytest.approx(h, abs=0.8)
        assert np.sign(t.found_peak_mm) == np.sign(h)
        assert t.location_error_mm < 10.0
        assert t.detected


def test_noise_has_the_requested_size_and_smooth_noise_is_shared_by_neighbours(head):
    rng = lambda: np.random.default_rng(5)
    independent = Harness(head, dict(config.SYNTHETIC, sensor_noise_mm=0.6, noise_kind="independent"))
    smooth = Harness(head, dict(config.SYNTHETIC, sensor_noise_mm=0.6, noise_kind="smooth"))
    a, b = independent.noise(rng()), smooth.noise(rng())
    assert a.shape == b.shape == independent.v.shape
    assert np.allclose(a.std(), 0.6, rtol=0.03) and np.allclose(b.std(), 0.6, rtol=0.001)   # same size ...
    # ... but a point and its nearest neighbour agree only for smooth noise: their difference is much smaller
    near = cKDTree(independent.v).query(independent.v, k=2)[1][:, 1]
    assert np.std(a - a[near]) > 0.8 and np.std(b - b[near]) < 0.5 * np.std(a - a[near])
    # the default must stay what every earlier result used: one Gaussian draw per vertex and axis
    assert np.array_equal(Harness(head).noise(rng()), rng().normal(0.0, config.SYNTHETIC["sensor_noise_mm"], a.shape))


def test_noise_floor_is_small_but_not_zero(harness, sites):
    res = run_small(harness, sites, [3.0])
    assert 0.1 < res.noise_floor_mm < 1.0
    assert res.noise_floor_mm >= res.noise_floor_mean_mm


def test_one_millimetre_bump_size_is_roughly_right(harness, sites):
    res = run_small(harness, sites, [1.0])
    assert res.trials[0].found_height_mm == pytest.approx(1.0, abs=0.6)


def test_same_seed_gives_same_numbers(harness, sites):
    a = run_small(harness, sites, [2.0], seed=11)
    b = run_small(harness, sites, [2.0], seed=11)
    c = run_small(harness, sites, [2.0], seed=12)
    assert a.trials[0].found_height_mm == pytest.approx(b.trials[0].found_height_mm, rel=1e-9)
    assert a.noise_floor_mm == pytest.approx(b.noise_floor_mm, rel=1e-9)
    assert a.noise_floor_mm != c.noise_floor_mm


def test_summary_structure(harness, sites):
    pts, st = sites
    res = harness.run({k: pts[k] for k in ("right cheek", "chin")}, st, heights=[2.0, 5.0],
                      trials=2, noise_repeats=2, seed=3)
    s = res.summary()
    assert set(s["per_height"]) == {"2", "5"} and set(s["per_site"]) == {"right cheek", "chin"}
    assert s["per_height"]["5"]["n"] == 4 and s["overall"]["n"] == 8
    assert 0.0 <= s["overall"]["detection_rate"] <= 1.0
    # 5 mm bumps on a cheek and on the strongly curved chin: reads somewhat low on the chin
    assert s["per_height"]["5"]["found_mean_mm"] == pytest.approx(5.0, abs=1.3)
    assert s["settings"]["sensor_noise_mm"] == config.SYNTHETIC["sensor_noise_mm"]
    assert "chin" in {t.site for t in res.trials}


# ---- chin finder -------------------------------------------------------------
# Reference chins of the two prepared meshes, checked by eye in the side view: the middle of
# the chin pad, below the mouth (y in mm of the prepared mesh; the mouth/lips are ~25-40 mm higher).
REFERENCE_CHIN_Y = {"head_mm.ply": 9.0, "female_head_mm.ply": -35.0}


@pytest.mark.parametrize("name", sorted(REFERENCE_CHIN_Y))
def test_chin_is_on_the_chin_not_the_mouth_on_real_meshes(name):
    path = config.DATA_DIR / name
    if not path.exists():
        pytest.skip(f"{path} not present")
    mesh = clean_mesh(load_mesh(path))
    pts, _, notes = face_sites_with_notes(np.asarray(mesh.vertices))
    assert notes == [], "the chin should be found, not guessed"
    assert pts["chin"][1] == pytest.approx(REFERENCE_CHIN_Y[name], abs=8.0)


def chin_and_notes(mesh):
    pts, _, notes = face_sites_with_notes(np.asarray(mesh.vertices))
    return pts["chin"], notes


def moved(mesh, vertices, triangles=None):
    t = np.asarray(mesh.triangles) if triangles is None else triangles
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices), o3d.utility.Vector3iVector(t))
    m.compute_vertex_normals()
    return m


def test_chin_finder_is_stable_under_scale_noise_tilt_sparsity_and_cropping(head):
    """The same head, changed the way a different model might differ, must give the same chin."""
    v = np.asarray(head.vertices)
    base, notes = chin_and_notes(head)
    assert notes == []

    # bigger head: everything is a fraction of the head depth, so the chin scales with it
    chin, n = chin_and_notes(moved(head, v * 1.25))
    assert n == [] and np.linalg.norm(chin - base * 1.25) < 2.0

    # sparse mesh (a coarser scan)
    sparse = head.simplify_quadric_decimation(8_000)
    sparse.remove_unreferenced_vertices()
    chin, n = chin_and_notes(sparse)
    assert n == [] and np.linalg.norm(chin - base) < 10.0

    # sensor noise
    rng = np.random.default_rng(0)
    chin, n = chin_and_notes(moved(head, v + rng.normal(0, 0.5, v.shape)))
    assert n == [] and np.linalg.norm(chin - base) < 10.0

    # head tilted forward / back by 8 degrees (the profile is rotated with it)
    for pitch in (-8, 8):
        r = Rotation.from_euler("x", pitch, degrees=True).as_matrix()
        chin, n = chin_and_notes(moved(head, v @ r.T))
        assert n == [] and np.linalg.norm(chin - r @ base) < 10.0

    # mesh that ends just below the chin (no neck): the end of the surface acts as the edge
    lo, hi = head_box(v, config.PROFILES[config.ACTIVE_PROFILE]["head_crop"])
    cut_y = base[1] - 0.10 * (hi[2] - lo[2]) - 4.0
    tri = np.asarray(head.triangles)
    cut = o3d.geometry.TriangleMesh(head)
    cut.remove_triangles_by_mask(~(v[tri][:, :, 1] > cut_y).all(axis=1))
    cut.remove_unreferenced_vertices()
    chin, n = chin_and_notes(cut)
    assert n == [] and np.linalg.norm(chin - base) < 4.0


def test_chin_finder_says_so_when_it_has_to_guess():
    """A surface with no edge under the chin (a gently sloping sheet): the site is a
    proportion-based guess and find_chin must report found = False."""
    ys = np.linspace(-250, 0, 126)
    xs = np.linspace(-50, 50, 21)
    v = np.array([[x, y, 100.0 - 0.05 * abs(y)] for y in ys for x in xs])
    nose = np.array([0.0, 0.0, 100.0])
    point, info = find_chin(v, nose, head_depth_mm=200.0, head_half_width_mm=50.0)
    assert info["found"] is False and info["method"] == "guess"
    assert point[1] == pytest.approx(-0.35 * 200.0, abs=4.0)
