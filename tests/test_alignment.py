"""Milestone 1 tests: recover a known rigid motion with stable-region ICP.

Convention: target = the reference mesh, source = target moved by a known T.
Aligning source to target must therefore give inv(T). Pass criteria are the
tolerances in config.ICP.
"""

import numpy as np
import open3d as o3d
import pytest
from scipy.spatial.transform import Rotation

import config
from src.core.alignment import icp_align, region_boxes, points_in_boxes, transform_error
from src.core.mesh_io import clean_mesh, load_mesh
from src.core.orientation import face_confidence, find_nose_tip

PROFILE = config.PROFILES[config.ACTIVE_PROFILE]


@pytest.fixture(scope="module")
def target():
    return clean_mesh(load_mesh())


def make_transform(euler_deg, shift_mm):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    T[:3, 3] = shift_mm
    return T


def moved_copy(mesh, T):
    m = o3d.geometry.TriangleMesh(mesh)
    m.transform(T)
    m.compute_vertex_normals()
    return m


def check_recovery(target, source, T_known):
    result = icp_align(source, target)
    # result.transform should undo T_known, so composing them gives identity.
    angle, dist = transform_error(result.transform @ T_known, np.eye(4),
                                  np.asarray(target.vertices))
    assert angle < config.ICP["rotation_tolerance_deg"], f"rotation error {angle:.3f} deg"
    assert dist < config.ICP["translation_tolerance_mm"], f"point error {dist:.3f} mm"
    return result


@pytest.mark.parametrize("euler,shift", [
    ((5, -4, 3), (4, -3, 6)),
    ((12, 10, -8), (-10, 8, 5)),
    ((-15, 6, 15), (15, -12, 10)),
])
def test_recovers_known_transform(target, euler, shift):
    T = make_transform(euler, shift)
    check_recovery(target, moved_copy(target, T), T)


def test_identity_is_stable(target):
    check_recovery(target, moved_copy(target, np.eye(4)), np.eye(4))


def test_recovers_with_sensor_noise(target):
    """0.3 mm Gaussian noise per vertex (a plausible scanner noise level)."""
    rng = np.random.default_rng(config.SYNTHETIC["random_seed"])
    T = make_transform((8, -6, 5), (6, 4, -7))
    src = moved_copy(target, T)
    v = np.asarray(src.vertices) + rng.normal(0, 0.3, (len(src.vertices), 3))
    src.vertices = o3d.utility.Vector3dVector(v)
    check_recovery(target, src, T)


def test_change_outside_stable_regions_does_not_bias_alignment(target):
    """A 5 mm bump on the lower face must not drag the fit: that is the point of
    aligning on stable regions only."""
    T = make_transform((6, 5, -4), (5, -5, 4))
    src = moved_copy(target, np.eye(4))
    v = np.asarray(src.vertices).copy()
    n = np.asarray(src.vertex_normals)
    boxes = region_boxes(v, PROFILE)
    # Pick a spot near the chin/cheek: front of the face, low in the head box.
    bmin = v[v[:, 1] >= v[:, 1].min() + 0.5 * np.ptp(v[:, 1])].min(axis=0)
    centre = np.array([0.0, bmin[1] + 15.0, v[:, 2].max() - 15.0])
    d = np.linalg.norm(v - centre, axis=1)
    near = d < 15.0
    assert not points_in_boxes(v[near], boxes).any(), "bump must lie outside stable regions"
    v[near] += n[near] * (5.0 * (1 - d[near] / 15.0))[:, None]
    src.vertices = o3d.utility.Vector3dVector(v)
    src = moved_copy(src, T)
    check_recovery(target, src, T)


def test_stable_regions_are_not_empty_and_small(target):
    """Sanity check on the region definition itself (head crop + fractions)."""
    v = np.asarray(target.vertices)
    mask = points_in_boxes(v, region_boxes(v, PROFILE))
    frac = mask.mean()
    assert mask.sum() >= config.ICP["min_region_points"]
    assert frac < 0.5, "stable regions should be a minority of the surface"


def test_face_direction_matches_config(target):
    direction, _, scores = find_nose_tip(np.asarray(target.vertices), config.UP_AXIS)
    assert direction == config.FACE_AXIS
    # the same confidence measure the prepare tool warns on: front/back asymmetry vs left/right
    assert face_confidence(scores) > config.PREPARE["min_orientation_margin"], "face direction too uncertain"


def test_reported_rmse_reflects_true_alignment_quality(target):
    """An exact copy, moved and re-aligned, must report a small residual (well below
    config.QUALITY's 1.0 mm warn level). Open3D's own inlier RMSE is ~1.5 mm here
    because of the region margin, which is why we recompute it."""
    T = make_transform((8, -6, 5), (6, 4, -7))
    result = icp_align(moved_copy(target, T), target)
    assert result.rmse_mm < 0.5
    assert result.rmse_mm < config.QUALITY["max_alignment_rmse_mm_warn"]
    assert result.fitness > 0.99


@pytest.mark.parametrize("crop", [0.2, 0.4, 0.5])
def test_recovers_when_the_scans_are_cropped_differently(target, crop):
    """Real scans will not all end at the same height. Source = the same head with the bottom
    `crop` of its height cut off, then moved. The old PCA start failed from 20-40% on."""
    v = np.asarray(target.vertices)
    cut = v[:, 1].min() + crop * np.ptp(v[:, 1])
    cropped = target.select_by_index(np.where(v[:, 1] >= cut)[0])
    T = make_transform((8, -6, 10), (9, -7, 11))
    result = icp_align(moved_copy(cropped, T), target)
    angle, dist = transform_error(result.transform @ T, np.eye(4), np.asarray(cropped.vertices))
    assert angle < config.ICP["rotation_tolerance_deg"], f"rotation error {angle:.2f} deg"
    assert dist < config.ICP["translation_tolerance_mm"], f"point error {dist:.2f} mm"


def test_failed_alignment_raises_instead_of_returning_garbage(target):
    """A head nodded by 90 degrees is far outside what ICP can recover. The program must say so
    and not hand back a wrong transform that would produce a heatmap full of fake changes."""
    source = moved_copy(target, make_transform((90, 0, 0), (0, 0, 0)))
    with pytest.raises(ValueError, match="alignment failed") as e:
        icp_align(source, target)
    # each value next to its own limit, and which failed (Ask's model mixed them up in the old "limits a / b", 12-04)
    assert "failed on the residual and fitness: residual" in str(e.value) and "(fail below 0.8)" in str(e.value)


FEMALE = config.DATA_DIR / "female_head_mm.ply"


@pytest.mark.skipif(not FEMALE.exists(), reason="data/female_head_mm.ply not present")
@pytest.mark.parametrize("crop", [0.2, 0.4])
def test_female_head_recovers_when_cropped(crop):
    """The old start failed on this mesh already at a 20% crop (2 of 4 runs wrong, 1 crash)."""
    mesh = clean_mesh(load_mesh(FEMALE))
    v = np.asarray(mesh.vertices)
    cut = v[:, 1].min() + crop * np.ptp(v[:, 1])
    cropped = mesh.select_by_index(np.where(v[:, 1] >= cut)[0])
    T = make_transform((12, -8, 15), (10, -9, 12))
    result = icp_align(moved_copy(cropped, T), mesh)
    angle, dist = transform_error(result.transform @ T, np.eye(4), np.asarray(cropped.vertices))
    assert angle < config.ICP["rotation_tolerance_deg"] and dist < config.ICP["translation_tolerance_mm"]
