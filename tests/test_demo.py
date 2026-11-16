"""Milestone 6 tests: the demo viewer's scene, built without opening a window (no GPU, no display)."""

import numpy as np
import pytest

import config
from src.ai.report import demo_later_scan
from src.core.mesh_io import clean_mesh, load_mesh
from src.synthetic.sites import cheek_points
from src.viewer.demo import build_scene


@pytest.fixture(scope="module")
def head():
    return clean_mesh(load_mesh())


def test_scene_marks_the_simulated_changes(head):
    """Demo scan = +3 mm on the subject's right cheek, -2 mm on the left: both are above a 0.6 mm
    floor, so both get a ball, and each ball sits on its cheek (within the 20 mm bump radius)."""
    scene = build_scene(head, demo_later_scan(head), noise_floor_mm=0.6)
    heat = scene["heatmap"]
    assert len(heat.vertex_colors) == len(heat.vertices) == len(scene["second"].vertices)
    assert len(scene["markers"]) == 2
    right, left, _ = cheek_points(np.asarray(head.vertices), config.UP_AXIS)
    for ball, cheek in zip(scene["markers"], (right, left)):          # marker order: outward, inward
        assert np.linalg.norm(ball.get_center() - cheek) < config.SYNTHETIC["bump_radius_mm"]


def test_no_marker_without_a_noise_floor(head):
    """Without a measured noise floor nothing can be called a change, so nothing is pointed at."""
    assert build_scene(head, demo_later_scan(head))["markers"] == []
