"""Milestone 7b tests: the anomaly detector's parts on made-up data (no mesh, a second of training).
The comparison with the baseline on the real heads is the figure script, not a test."""

import numpy as np

import config
from src.ai import anomaly


def flat_sheet():
    """A flat 80 x 80 mm sheet of points 2 mm apart, facing +Z."""
    x, y = np.meshgrid(np.arange(-40.0, 41.0, 2.0), np.arange(-40.0, 41.0, 2.0))
    v = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    return v, np.tile([0.0, 0.0, 1.0], (len(v), 1))


def test_patches_average_the_field_and_keep_its_direction():
    v, normals = flat_sheet()
    centre = int(np.argmin(np.linalg.norm(v, axis=1)))               # the point in the middle
    grid = anomaly.PatchGrid(v, normals, np.array([centre]), radius_mm=15.0, cells=5)
    assert np.allclose(grid.patches(np.full(len(v), 2.5)), 2.5)      # a constant field stays that constant
    # a field that grows with height must grow along one axis of the patch and be flat along the other
    patch = grid.patches(v[:, "xyz".index(config.UP_AXIS)]).reshape(5, 5)
    assert np.all(np.diff(patch, axis=1) > 0) and np.allclose(np.diff(patch, axis=0), 0.0)


def test_a_patch_unlike_the_training_data_scores_higher():
    """Trained on pure noise, the network must rebuild a strong smooth blob worse than any noise patch."""
    rng = np.random.default_rng(0)
    model = anomaly.train(rng.normal(size=(4000, 25)), epochs=5, seed=0)
    noise = anomaly.scores(model, rng.normal(size=(500, 25)))
    blob = anomaly.scores(model, rng.normal(size=(20, 25)) + 8.0)
    assert noise.shape == (500,) and blob.min() > noise.max()
