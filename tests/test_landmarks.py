"""Milestone 4 tests: face landmark distances on a mesh (render a front view, detect landmarks, project
back to exact 3D points).

Three layers, from cheap to expensive:
  1. renderer geometry: no model needed, uses synthetic meshes with a known answer (left/right and
     up/down must not be mirrored; every pixel must map back to a point ON the surface)
  2. metric maths: pure numpy on known points (and rigid-motion invariance)
  3. detection on the real heads: needs models/face_landmarker.task and the private meshes; skipped
     with a reason when either is missing
"""

import numpy as np
import open3d as o3d
import pytest
from scipy.spatial.transform import Rotation

import config
from src.core.mesh_io import clean_mesh, load_mesh
from src.metrics.landmarks import (FrontView, LandmarkDetector, LandmarkError, landmark_metrics,
                                   render_front, sample_points)

MODEL = config.LANDMARKS["model"]
needs_model = pytest.mark.skipif(not MODEL.exists(), reason=f"{MODEL} not downloaded")


# ---- 1. renderer geometry --------------------------------------------------------------------
def sphere_at(centre, radius=10.0):
    s = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=30)
    s.translate(centre)
    s.compute_vertex_normals()
    return s


def view_of(mesh):
    """Render with an explicit frame (the synthetic meshes are not heads, so no head_box)."""
    return render_front(mesh, centre=np.zeros(3), half_extent=40.0, size=128, distance_mm=500.0)


def hit_centroid(view):
    rows, cols = np.nonzero(view.hit)
    return rows.mean(), cols.mean()


def test_subject_left_is_on_the_image_right():
    """+X is the subject's LEFT; in a normal (un-mirrored) photo it appears on the image RIGHT.
    Open3D's own pinhole grid runs the other way, which mirrored the first prototype."""
    view = view_of(sphere_at((20.0, 0.0, 0.0)))
    row, col = hit_centroid(view)
    assert col > view.points.shape[1] / 2 + 10
    assert np.nanmean(view.points[view.hit][:, 0]) > 10.0          # and its 3D points really have x > 0


def test_up_is_at_the_image_top():
    view = view_of(sphere_at((0.0, 20.0, 0.0)))
    row, _ = hit_centroid(view)
    assert row < view.points.shape[0] / 2 - 10                      # row 0 is the top of the image
    assert np.nanmean(view.points[view.hit][:, 1]) > 10.0


def test_every_pixel_maps_back_to_a_point_on_the_surface():
    mesh = sphere_at((0.0, 0.0, 0.0), radius=25.0)
    view = view_of(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    probe = view.points[view.hit][::37].astype(np.float32)
    assert len(probe) > 20
    assert scene.compute_distance(o3d.core.Tensor(probe)).numpy().max() < 1e-2
    assert not view.hit[0, 0]                                       # a corner looks past the sphere
    assert np.isnan(view.points[0, 0]).all()


def test_image_is_rgb_float_and_background_is_flat():
    view = view_of(sphere_at((0.0, 0.0, 0.0), radius=25.0))
    assert view.image.shape == (128, 128, 3) and view.image.dtype == np.float64
    assert 0.0 <= view.image.min() and view.image.max() <= 1.0
    assert np.allclose(view.image[0, 0], view.image[0, -1])         # same background colour


def test_sample_points_is_sub_pixel_exact_on_a_plane():
    """On a flat wall facing the camera the back-projection must be linear in the pixel position."""
    plane = o3d.geometry.TriangleMesh.create_box(width=200.0, height=200.0, depth=1.0)
    plane.translate((-100.0, -100.0, -1.0))                         # front face at z = 0
    plane.compute_vertex_normals()
    view = view_of(plane)
    # an arbitrary sub-pixel position; the pixel grid spans [-half, +half] over `size` pixels
    px = np.array([[40.3, 70.8], [90.0, 20.5]])
    p = sample_points(view, px)
    size = view.image.shape[0]
    half = 40.0
    # pinhole camera: the extent seen at the surface (z = 0) is slightly more than half_extent only if the
    # surface is closer than the frame centre; here centre and surface coincide, so x = (u/size - 0.5) * 2 * half
    expected_x = (px[:, 0] / size - 0.5) * 2 * half
    expected_y = -(px[:, 1] / size - 0.5) * 2 * half
    assert p[:, 0] == pytest.approx(expected_x, abs=0.05)
    assert p[:, 1] == pytest.approx(expected_y, abs=0.05)
    assert p[:, 2] == pytest.approx([0.0, 0.0], abs=1e-3)


def test_sample_points_is_nan_for_pixels_outside_the_image():
    """MediaPipe can place a landmark outside the picture (a chin cut off at the bottom edge). Clipping the
    four corner indices to the border used to return the BORDER point: a wrong 3D point instead of NaN."""
    plane = o3d.geometry.TriangleMesh.create_box(width=200.0, height=200.0, depth=1.0)
    plane.translate((-100.0, -100.0, -1.0))
    plane.compute_vertex_normals()
    view = view_of(plane)
    size = view.image.shape[0]
    outside = np.array([[-500.0, 64.0], [600.0, 64.0], [64.0, -300.0], [64.0, 600.0], [-2.0, -2.0]])
    assert np.isnan(sample_points(view, outside)).all()
    edge = np.array([[0.2, 64.0], [size - 0.2, 64.0], [64.0, 0.2], [64.0, size - 0.2]])    # inside the image
    assert np.isfinite(sample_points(view, edge)).all()


def test_sample_points_returns_nan_off_the_surface():
    view = view_of(sphere_at((0.0, 0.0, 0.0), radius=10.0))
    assert np.isnan(sample_points(view, np.array([[2.0, 2.0]]))).all()


# ---- 2. metric maths ---------------------------------------------------------------------------
def face_points():
    """A flat 'face' in the z = 0 plane plus a nose tip 20 mm in front of it (+z)."""
    return {
        "eye_outer_right": np.array([-45.0, 30.0, 0.0]), "eye_outer_left": np.array([45.0, 30.0, 0.0]),
        "mouth_right": np.array([-25.0, -30.0, 0.0]), "mouth_left": np.array([25.0, -30.0, 0.0]),
        "nose_wing_right": np.array([-15.0, 0.0, 5.0]), "nose_wing_left": np.array([15.0, 0.0, 5.0]),
        "nose_tip": np.array([0.0, 0.0, 20.0]), "chin": np.array([0.0, -70.0, -3.0]),
    }


def test_metrics_known_values():
    m = landmark_metrics(face_points())
    assert m["inter_ocular_distance"] == pytest.approx(90.0)
    assert m["mouth_width"] == pytest.approx(50.0)
    assert m["nose_width"] == pytest.approx(30.0)
    assert m["nose_tip_projection"] == pytest.approx(20.0)          # in front of the eye/mouth plane
    assert m["nose_to_chin"] == pytest.approx(np.linalg.norm([0.0, 70.0, 23.0]))
    assert set(m) == set(config.PROFILES["face"]["landmark_metrics"])


def test_nose_projection_is_negative_for_a_nose_behind_the_plane():
    pts = face_points()
    pts["nose_tip"] = np.array([0.0, 0.0, -8.0])
    assert landmark_metrics(pts)["nose_tip_projection"] == pytest.approx(-8.0)


def test_metrics_do_not_change_when_the_head_moves():
    """Every metric is a distance, so any rigid motion (turn, tilt, shift) must leave it unchanged."""
    pts = face_points()
    R = Rotation.from_euler("xyz", (12, -20, 7), degrees=True).as_matrix()
    moved = {k: R @ p + np.array([30.0, -50.0, 120.0]) for k, p in pts.items()}
    a, b = landmark_metrics(pts), landmark_metrics(moved)
    for k in a:
        assert b[k] == pytest.approx(a[k], abs=1e-9), k


def test_metrics_reject_a_missing_landmark():
    pts = face_points()
    pts["mouth_left"] = np.full(3, np.nan)
    with pytest.raises(LandmarkError, match="mouth_left"):
        landmark_metrics(pts)


# ---- 3. detection on the real heads -----------------------------------------------------------
@pytest.fixture(scope="module")
def head():
    return clean_mesh(load_mesh())                                   # head_mm.ply (skips if it is missing)


@pytest.fixture(scope="module")
def detector():
    return LandmarkDetector()


def test_missing_model_gives_a_clear_error(tmp_path):
    with pytest.raises(LandmarkError, match="face_landmarker.task"):
        LandmarkDetector(tmp_path / "face_landmarker.task")


@needs_model
def test_a_face_is_found_and_the_landmarks_sit_on_the_surface(detector, head):
    lm = detector.detect(head)
    assert lm.pixels.shape == (478, 2)
    assert set(lm.points) == set(config.PROFILES["face"]["landmarks"]["indices"])
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(head))
    pts = np.array(list(lm.points.values()), dtype=np.float32)
    assert scene.compute_distance(o3d.core.Tensor(pts)).numpy().max() < 1.0    # mm: bilinear between pixels


@needs_model
def test_landmarks_have_the_right_sides_and_order(detector, head):
    """Subject's right = -X (image left). Eyes above the nose tip, mouth and chin below it."""
    p = detector.detect(head).points
    assert p["eye_outer_right"][0] < 0 < p["eye_outer_left"][0]
    assert p["mouth_right"][0] < 0 < p["mouth_left"][0]
    assert p["nose_wing_right"][0] < 0 < p["nose_wing_left"][0]
    assert p["eye_outer_left"][1] > p["nose_tip"][1] > p["mouth_left"][1] > p["chin"][1]


@needs_model
def test_distances_are_in_human_ranges(detector, head):
    """Wide ranges (this head's scale is itself an estimate): they catch gross errors only, such as a
    landmark landing on the background or the wrong side of the head."""
    m = landmark_metrics(detector.detect(head).points)
    assert 55 < m["inter_ocular_distance"] < 120
    assert 30 < m["mouth_width"] < 75
    assert 18 < m["nose_width"] < 50
    assert 5 < m["nose_tip_projection"] < 45
    assert 40 < m["nose_to_chin"] < 110


@needs_model
def test_no_face_raises_a_landmark_error(detector):
    box = o3d.geometry.TriangleMesh.create_box(width=300.0, height=300.0, depth=50.0)
    box.translate((-150.0, -150.0, -50.0))
    box.compute_vertex_normals()
    with pytest.raises(LandmarkError, match="no face"):
        detector.detect(box, centre=np.zeros(3), half_extent=150.0)
