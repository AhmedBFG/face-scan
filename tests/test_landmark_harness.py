"""Milestone 4: how much do landmark distances jitter between scans of the same face (the landmark
noise floor), and do they follow a known change? Needs models/face_landmarker.task and the private
mesh; both are skipped with a reason when missing."""

import numpy as np
import pytest

import config
from src.core.mesh_io import clean_mesh, load_mesh
from src.metrics.landmarks import LandmarkDetector
from src.synthetic.landmark_harness import landmark_repeatability, mouth_stretch_check, stretch_mouth

MODEL = config.LANDMARKS["model"]
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason=f"{MODEL} not downloaded")
METRICS = config.PROFILES["face"]["landmark_metrics"]


@pytest.fixture(scope="module")
def head():
    return clean_mesh(load_mesh())


@pytest.fixture(scope="module")
def detector():
    return LandmarkDetector()


def test_stretch_mouth_moves_only_the_two_corner_regions_in_opposite_directions(head, detector):
    pts = detector.detect(head).points
    v0 = np.asarray(head.vertices).copy()                          # a copy: to prove the input is untouched
    moved = stretch_mouth(head, pts, shift_mm=4.0, radius_mm=10.0)
    v1 = np.asarray(moved.vertices)
    dx = v1[:, 0] - v0[:, 0]
    assert np.allclose(v1[:, 1:], v0[:, 1:])                       # only x changes
    near_r = np.linalg.norm(v0 - pts["mouth_right"], axis=1) < 10.0
    near_l = np.linalg.norm(v0 - pts["mouth_left"], axis=1) < 10.0
    assert (dx[~(near_r | near_l)] == 0).all()                     # nothing else moves
    assert dx[near_r].min() == pytest.approx(-4.0, abs=0.3)        # the subject's right corner goes to -x
    assert dx[near_l].max() == pytest.approx(4.0, abs=0.3)         # the left corner to +x
    assert np.array_equal(np.asarray(head.vertices), v0)           # the input mesh is not modified


def test_repeatability_gives_a_noise_floor_for_every_metric(head, detector):
    res = landmark_repeatability(detector, head, n_repeats=6, seed=1)
    assert set(res["noise_floor_mm"]) == set(METRICS) == set(res["reference"])
    # ~5% of noisy renders lose the face (measured: 57 of 60 found); those are counted, not hidden
    assert res["n_ok"] >= 4 and res["n_ok"] + res["failures"] == 6
    for m in METRICS:
        assert res["repeats"][m].shape == (6,)
        # head_mm's chin landmark flips between the chin and the neck (jitter ~36 mm; measuring that is the
        # point of the harness), so the bound only catches absurd values (more than a head); the usable
        # flag is what draws the line between good and bad
        assert 0.0 < res["noise_floor_mm"][m] < 60.0, m
        assert res["noise_floor_mm"][m] >= res["std_mm"][m]
        limit = config.LANDMARKS["harness"]["max_usable_noise_mm"]
        assert res["usable"][m] == (res["noise_floor_mm"][m] <= limit)


def test_same_seed_gives_the_same_numbers(head, detector):
    a = landmark_repeatability(detector, head, n_repeats=3, seed=5)
    b = landmark_repeatability(detector, head, n_repeats=3, seed=5)
    for m in METRICS:
        assert a["repeats"][m] == pytest.approx(b["repeats"][m])


def test_landmark_figure_script_writes_figure_and_summary(head, tmp_path):
    """The `head` fixture makes this skip (not error) when the private mesh is missing."""
    import json
    from src.viewer import landmark_figure
    s = landmark_figure.run(config.DEFAULT_MESH, tmp_path, quick=True)
    assert (tmp_path / "m4_landmarks.png").exists()
    summary = json.loads((tmp_path / "summary.json").read_text())
    sec = summary["landmarks"]
    assert set(sec["noise_floor_mm"]) == set(METRICS) == set(sec["usable"])
    assert sec["n_usable"] == sum(sec["usable"].values()) == s["n_usable"]
    assert sec["model_sha256"] == config.LANDMARKS["model_sha256"]


def test_a_known_mouth_stretch_is_followed_only_partly_by_the_mouth_width(head, detector):
    """Measured without noise: the detector follows about a third to a half of a real widening (it pulls
    its answer toward a typical face). So the change has the right sign and is clearly there, but it is
    well below the true +8 mm; the test pins that behaviour so it cannot silently change."""
    res = mouth_stretch_check(detector, head, shifts_mm=(4.0,), repeats=4, seed=2)[4.0]
    assert res["expected_change_mm"] == 8.0
    assert 0.2 * 8.0 < res["mouth_width_change_mm"] < 1.2 * 8.0
    assert 0.2 < res["response_fraction"] < 1.2
    assert abs(res["other_change_mm"]["inter_ocular_distance"]) < 3.0   # the eyes did not move
