"""Identity check tests (milestone 7a). The rule and the history flag need nothing; the test on real
heads needs the private meshes and the ArcFace model file and is skipped without them."""

import pytest

import config
from src.ai import history, identity
from src.ai.quality import check_identity
from src.ai.report import demo_later_scan
from src.core.mesh_io import clean_mesh, load_mesh
from src.metrics.landmarks import LandmarkDetector
from test_report import analysis


def test_the_check_warns_below_the_limit_and_never_fails():
    limit = config.IDENTITY["min_similarity"]
    assert check_identity(limit + 0.1)["verdict"] == "pass"
    low = check_identity(-1.0)                                   # the lowest a cosine can be
    assert low["verdict"] == "warn" and "NOT" in low["reason"]


def test_a_mismatch_is_stored_and_flagged_in_the_history(tmp_path, monkeypatch):
    monkeypatch.setitem(config.HISTORY, "dir", tmp_path)
    a = analysis()
    assert history.entry_from(a)["identity_match"] is None       # no identity check in this analysis
    a["quality"]["checks"].append(check_identity(0.2))
    h = history.add_entry("anna", a, "2026-01-01", consent_date="2026-01-01")
    assert h["entries"][0]["identity_similarity"] == 0.2 and h["entries"][0]["identity_match"] is False
    assert "DIFFERENT PERSON?" in history.table(h)[0]


def test_same_head_scores_above_the_limit_and_another_head_below():
    """The same head re-scanned (simulated noise, motion and a 3 mm cheek change) must still be
    recognised; a different head must not."""
    if not config.IDENTITY["model"].exists():
        pytest.skip("needs models/w600k_r50.onnx, which is not in git")
    head = clean_mesh(load_mesh())
    other = clean_mesh(load_mesh(config.DATA_DIR / "female_head_mm.ply"))
    detector = LandmarkDetector()
    try:
        first, later, stranger = (detector.detect(m) for m in (head, demo_later_scan(head), other))
    finally:
        detector.close()
    limit = config.IDENTITY["min_similarity"]
    assert identity.crop(first).shape == (112, 112, 3)
    assert identity.similarity(first, later) > limit > identity.similarity(first, stranger)
