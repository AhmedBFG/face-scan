"""Noise-kind detector (src/ai/noise_kind.py) and its quality check. The check and the saved network need no
mesh; the measurement on the real head is skipped when the private mesh is missing."""
import numpy as np
import pytest

import config
from src.ai import noise_kind as nk
from src.ai.classifier import SmallClassifier
from src.ai.quality import check_noise_kind


def noise(kind, s=0.7):
    return {"kind": kind, "smoothness": s, "by": "hand rule"}


def test_only_smooth_noise_against_an_independent_floor_warns():
    warn = check_noise_kind(noise("smooth"), "independent")
    assert warn["verdict"] == "warn" and "two to three times" in warn["reason"] and "--noise-kind smooth" in warn["reason"]
    assert check_noise_kind(noise("smooth"), "smooth")["verdict"] == "pass"
    safe = check_noise_kind(noise("independent", 0.3), "smooth")
    assert safe["verdict"] == "pass" and "safe side" in safe["reason"]
    none = check_noise_kind(noise("smooth"), None)                      # no floor: nothing to mismatch
    assert none["verdict"] == "pass" and "floor" not in none["reason"]


def test_a_saved_network_predicts_the_same_after_loading(tmp_path):
    x = np.array([[0.2, 0.1, -0.5], [0.3, 0.2, -0.4], [0.7, 0.6, -0.5], [0.65, 0.55, -0.3]] * 5)
    labels = ["independent", "independent", "smooth", "smooth"] * 5
    model = SmallClassifier(nk.CLASSES).fit(x, labels)
    model.save(tmp_path / "m.pt")
    again = SmallClassifier.load(tmp_path / "m.pt")
    assert again.predict(x) == model.predict(x) and again.classes == list(nk.CLASSES)


def test_smooth_noise_reads_smoother_and_the_rule_is_used_without_a_network(monkeypatch, tmp_path):
    if not config.DEFAULT_MESH.exists():
        pytest.skip("needs the private mesh data/head_mm.ply")
    from src.synthetic.harness import Harness
    from src.viewer.runs import load_target
    h = Harness(load_target(None)[0])
    rng = np.random.default_rng(3)
    found = {}
    for kind in nk.CLASSES:
        h.cfg["noise_kind"], h.cfg["sensor_noise_mm"] = kind, 0.6
        found[kind] = nk.features(h, h.scan([], rng)[0])[0]
    assert found["independent"] < config.NOISE_KIND["rule_smoothness"] < found["smooth"]   # 1/sqrt(30) vs ~0.7
    monkeypatch.setitem(config.NOISE_KIND, "model", tmp_path / "missing.pt")
    d = h.scan([], rng)[0]                                             # still smooth 0.6 mm
    seen = nk.detect(h, d)
    assert seen["kind"] == "smooth" and seen["by"].startswith("hand rule")
    (tmp_path / "missing.pt").write_text("not a model")               # a broken file: the rule, not a crash
    broken = nk.detect(h, d)
    assert broken["kind"] == "smooth" and "could not be used" in broken["by"]
