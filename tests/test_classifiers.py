"""Tests of the two learned extensions (quality checker, change type) and their shared classifier.
Made-up data and a sphere only, so no private mesh is needed. The comparisons on the real heads are
the figure scripts, not tests."""

from types import SimpleNamespace

import numpy as np

import config
from src.ai import change_type, quality_learned
from src.ai.classifier import SmallClassifier
from src.synthetic.bumps import bump_shape
from test_quality import sphere


def test_the_classifier_learns_two_clearly_separate_groups():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0.0, 1.0, (100, 3)), rng.normal(6.0, 1.0, (100, 3))]) * [1.0, 1000.0, 0.01]
    model = SmallClassifier(("low", "high")).fit(x, ["low"] * 100 + ["high"] * 100)
    assert model.predict([[0.0, 0.0, 0.0], [6.0, 6000.0, 0.06]]) == ["low", "high"]


def test_a_degraded_scan_is_labelled_by_its_defect_and_the_features_show_it(monkeypatch):
    mesh, rng = sphere(), np.random.default_rng(1)
    monkeypatch.setitem(config.QUALITY_LEARNED, "hole_share", 0.0)
    monkeypatch.setitem(config.QUALITY_LEARNED, "noise_mm", (0.05, 0.05))
    clean, label = quality_learned.degrade(mesh, rng)
    assert label == "usable" and quality_learned.rule_label(clean) == "usable"
    monkeypatch.setitem(config.QUALITY_LEARNED, "hole_share", 1.0)
    monkeypatch.setitem(config.QUALITY_LEARNED, "hole_mm", (40.0, 40.0))
    holed, label = quality_learned.degrade(mesh, rng)
    assert label == "not usable" and quality_learned.rule_label(holed) == "not usable"
    assert 30.0 < quality_learned.features(holed)[1] < 50.0 and quality_learned.features(clean)[1] == 0.0


def test_change_features_tell_local_broad_and_tilted_apart():
    x, y = np.meshgrid(np.arange(-60.0, 61.0, 2.0), np.arange(-60.0, 61.0, 2.0))
    v = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    sheet = SimpleNamespace(v=v, head=np.ones(len(v), dtype=bool), smooth=lambda d: d)   # flat, no smoothing
    r = np.linalg.norm(v, axis=1)
    fields = {"no change": np.full(len(v), 0.1), "local change": 3.0 * bump_shape(r, 20.0),
              "broad change": -3.0 * bump_shape(r, 50.0), "leftover misalignment": 0.03 * v[:, 0]}
    for label, field in fields.items():
        assert change_type.rule_label(change_type.features(sheet, field, floor=0.5)) == label
    assert change_type.rule_label(change_type.features(sheet, np.zeros(len(v)), floor=0.5)) == "no change"
