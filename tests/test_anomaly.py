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


def test_the_smoothed_variant_feeds_the_network_the_smoothed_map():
    from types import SimpleNamespace
    v, normals = flat_sheet()
    grid = anomaly.PatchGrid(v, normals, np.array([0, 800, 1600]), radius_mm=15.0, cells=5)
    fake_harness = SimpleNamespace(smooth=lambda d: np.full_like(d, 3.0))    # "smoothing" that is easy to see
    maps = [np.random.default_rng(i).normal(size=len(v)) for i in range(3)]
    raw = anomaly._set_scale(anomaly.Head("x", fake_harness, grid, 1.0, maps, [], []))
    assert np.isclose(np.std(np.concatenate([raw.patches(d) for d in maps])), 1.0)   # in units of its own noise
    smooth = anomaly.Head("x", fake_harness, grid, 2.0, maps, [], [], smoothed=True)
    p = smooth.patches(maps[0])
    assert np.allclose(p[p != 0], 1.5)        # 3.0 smoothed / scale 2.0 (pixels off the sheet's edge stay 0)


def test_folds_put_every_head_in_one_group_and_the_cap_takes_evenly_from_each_head():
    assert anomaly.fold_split(3, 5) == [[0], [1], [2]]                        # few heads: plain leave-one-out
    groups = anomaly.fold_split(58, 5)
    assert len(groups) == 5 and sorted(i for g in groups for i in g) == list(range(58))
    from types import SimpleNamespace
    heads = [SimpleNamespace(calibration=[0, 1], patches=lambda d, k=k: np.full((50, 25), 10.0 * k + d))
             for k in range(2)]                                              # 2 maps x 50 patches per head
    rng = np.random.default_rng(0)
    assert len(anomaly.training_set(heads, 1000, rng)) == 200                 # fits: nothing dropped
    capped = anomaly.training_set(heads, 60, rng)
    assert len(capped) == 60 and np.sum(capped[:, 0] < 10) == 30              # 30 from each head


def test_a_patch_unlike_the_training_data_scores_higher():
    """Trained on pure noise, the network must rebuild a strong smooth blob worse than any noise patch."""
    rng = np.random.default_rng(0)
    model = anomaly.train(rng.normal(size=(4000, 25)), epochs=5, seed=0)
    noise = anomaly.scores(model, rng.normal(size=(500, 25)))
    blob = anomaly.scores(model, rng.normal(size=(20, 25)) + 8.0)
    assert noise.shape == (500,) and blob.min() > noise.max()
