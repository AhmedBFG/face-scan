"""The how-sure map (src/ai/confidence.py): the classes, the range of a repeat scan, the sentence that reports it,
and one real run on the head (5 re-runs instead of 30, to stay quick)."""
import numpy as np
import pytest

import config
from src.ai import ask, confidence
from src.ai.numbers import confidence_line
from src.ai.report import demo_later_scan, interpretation, write_pdf
from src.core.alignment import icp_align
from src.core.mesh_io import clean_mesh, load_mesh
from src.ui.app import compare_args, format_report
from test_report import analysis

CONF = {"runs": 30, "failed_runs": 0, "likely": 0.9, "outward_range_mm": [2.21, 2.5], "inward_range_mm": [1.52, 1.78],
        "shares": {"clearly changed": 0.0077, "possibly changed": 0.0031, "within the noise": 0.9892},
        "clear_area_cm2": 10.5, "png": None}


def test_classes_against_the_noise_floor():
    low, high = np.array([0.7, -2.0, -0.5, 0.4, -0.9]), np.array([1.5, -0.8, 0.5, 0.9, 0.2])
    assert list(confidence.classify(low, high, 0.6)) == ["out", "in", "within", "possible", "possible"]


def test_the_range_is_wider_than_the_spread_of_the_reruns():
    # a repeat scan differs by TWO draws of noise: +- 1.645 x sqrt(2) x s (9 in 10), not the re-runs' own range
    assert confidence.half_width_factor() == pytest.approx(1.645 * 2 ** 0.5, abs=0.01)
    lo, hi = confidence.likely_range(2.4, [2.3, 2.5, 2.4, 2.35, 2.45])
    assert lo < 2.3 and hi > 2.5 and (lo + hi) / 2 == pytest.approx(2.4)


def test_the_sentence_the_report_the_window_and_ask_use():
    ch = {**analysis()["change"], "confidence": CONF}
    line = confidence_line(ch)
    assert "30 re-runs" in line and "2.2-2.5 mm outward" in line and "clearly changed 0.8% of the head" in line
    assert confidence_line({**ch, "confidence": None}) == "" and confidence_line(None) == ""
    assert "not measured" in confidence_line({**ch, "confidence": {"runs": 30, "failed_runs": 29, "note": "too few"}})
    a = analysis()
    a["change"]["confidence"] = CONF
    assert line in ask.ask_facts(a) and line in ask.answer(a, "How sure is it?")["text"]
    unmeasured = " ".join(ask.ask_facts(analysis()))
    assert "How sure (" not in unmeasured and "re-runs): a repeat scan" not in unmeasured   # only when it was measured
    assert "how sure: the report does not say" in unmeasured             # ... and Ask says so (12-07)
    assert compare_args("a.ply", "b.ply", False, "", "", confidence=True)[-1] == "--confidence"
    assert "--confidence" not in compare_args("a.ply", "b.ply", False, "", "")


def test_the_pdf_has_the_how_sure_section(tmp_path):
    a = analysis(tmp_path)
    a["change"]["confidence"] = CONF
    assert write_pdf(a, interpretation(a, use_llm=False), tmp_path / "sure.pdf").read_bytes().startswith(b"%PDF")


# ---- on the real head (skipped when the private mesh is missing) -------------------------------------------
@pytest.fixture(scope="module")
def demo():
    if not config.DEFAULT_MESH.exists():
        pytest.skip("head_mm.ply is private and not in the repository")
    head = clean_mesh(load_mesh())
    later = demo_later_scan(head)
    later.transform(icp_align(later, head).transform)
    later.compute_vertex_normals()
    return head, later


def test_the_simulated_swelling_is_clearly_changed_and_the_rest_is_noise(demo, tmp_path):
    head, aligned = demo
    s = confidence.confidence(head, aligned, 0.6, png=tmp_path / "sure.png", runs=5)
    assert s["runs"] == 5 and s["failed_runs"] == 0
    (ol, oh), (il, ih) = s["outward_range_mm"], s["inward_range_mm"]
    assert 1.8 < ol < 2.5 < oh < 3.2 and 1.0 < il < 1.7 < ih < 2.4          # the demo reads ~2.5 out, ~1.7 in
    sh = s["shares"]
    assert sh["within the noise"] > 0.9 and 0.002 < sh["clearly changed"] < 0.05     # two cheek patches, not the head
    assert sum(sh.values()) == pytest.approx(1.0, abs=1e-3)
    assert (tmp_path / "sure.png").stat().st_size > 20000
    nofloor = confidence.confidence(head, aligned, None, png=tmp_path / "x.png", runs=3)
    assert nofloor["shares"] is None and nofloor["png"] is None and nofloor["outward_range_mm"][1] > 0
    assert "How sure (3 re-runs)" in format_report({"quality": {"verdict": "pass", "checks": []}, "simulated": True,
                                                    "change": {**analysis()["change"], "confidence": nofloor},
                                                    "interpretation": "x", "interpretation_source": "template"})
