"""Milestone 5 tests: the report writer.

Layer 1 (template text + PDF) must work with nothing else installed or running. Layer 2 (local LLM) is
tested with a fake text generator, so no test ever talks to Ollama or uses the GPU.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import pytest
from scipy.spatial.transform import Rotation

from src.ai.report import (compare_scans, demo_later_scan, facts, interpretation, numbers_in,
                           validate_text, write_pdf)
from src.core.mesh_io import clean_mesh, load_mesh


def analysis(tmp_path=None, floor=0.6, compared=True):
    """A hand-made analysis (the dict compare_scans returns), so these tests need no mesh."""
    png = None
    if tmp_path is not None:
        png = tmp_path / "heat.png"
        fig, ax = plt.subplots(figsize=(4, 2))
        ax.plot([0, 1], [0, 1])
        fig.savefig(png)
        plt.close(fig)
    scan = {"file": "a.ply", "n_triangles": 100000, "vertex_spacing_mm": 2.31, "scale_applied": 1.0}
    change = {
        "outward": {"mm": 2.9, "where": "near the right cheek", "above_floor": floor is not None and 2.9 > floor},
        "inward": {"mm": 0.4, "where": "near the chin", "above_floor": floor is not None and 0.4 > floor},
        "noise_floor_mm": floor,
        "stats": {"mean_abs_mm": 0.18, "rms_mm": 0.24, "p95_abs_mm": 0.44, "frac_outward": 0.002,
                  "frac_inward": 0.001, "valid_fraction": 1.0},
        "regions": [{"region": r, "area_cm2": 52.0, "peak_outward_mm": o, "peak_inward_mm": i,
                     "changed_area_cm2": None if floor is None else a, "outward_ml": None if floor is None else vo,
                     "inward_ml": None if floor is None else vi}
                    for r, o, i, a, vo, vi in (("right cheek", 2.9, 0.1, 6.1, 0.84, 0.0),
                                               ("chin", 0.2, 0.4, 0.0, 0.0, 0.0))],
        "heatmap_png": str(png) if png else None,
    }
    checks = [{"scan": "first scan", "name": "holes", "verdict": "pass", "value": 0.0, "unit": "%",
               "reason": "no holes"},
              {"scan": "both scans", "name": "alignment", "verdict": "pass" if compared else "fail",
               "value": 0.23 if compared else None, "unit": "mm", "reason": "residual 0.23 mm"}]
    return {
        "reference": scan, "later": dict(scan, file="b.ply"), "simulated": True,
        "quality": {"verdict": "pass" if compared else "fail", "checks": checks},
        "alignment": {"rmse_mm": 0.23, "fitness": 1.0} if compared else None,
        "change": change if compared else None,
        "landmarks": {"rows": [{"name": "mouth width", "reference_mm": 41.2, "later_mm": 41.9,
                                "difference_mm": 0.7, "jitter_mm": 2.0, "note": "within jitter"}],
                      "note": None} if compared else None,
        "notes": [],
    }


# ---- number validation ---------------------------------------------------------------------------
def test_numbers_in_text():
    assert numbers_in("2.9 mm outward, floor 0.6 mm; 12 points") == [2.9, 0.6, 12.0]
    assert numbers_in("no numbers here") == []


def test_validate_accepts_only_text_whose_numbers_are_in_the_facts():
    f = facts(analysis())
    ok, _ = validate_text("An outward change of 2.9 mm was measured near the right cheek.", f)
    assert ok
    ok, why = validate_text("An outward change of 3.5 mm was measured.", f)
    assert not ok and "3.5" in why


def test_validate_rejects_a_diagnosis_and_too_many_sentences():
    f = facts(analysis())
    ok, why = validate_text("The 2.9 mm change suggests a disease.", f)
    assert not ok and "disease" in why
    ok, why = validate_text("One. Two. Three. Four.", f)
    assert not ok and "sentence" in why
    assert not validate_text("   ", f)[0]


# ---- interpretation: layer 1 and layer 2 ---------------------------------------------------------
def test_template_sentence_says_what_is_above_the_noise_floor():
    r = interpretation(analysis(), use_llm=False)
    assert r["source"] == "template"
    assert "2.9 mm near the right cheek, above the noise floor of 0.6 mm" in r["text"]
    assert "0.4 mm near the chin, within the noise floor" in r["text"]


def test_template_admits_a_missing_noise_floor_and_a_failed_alignment():
    assert "no noise floor" in interpretation(analysis(floor=None), use_llm=False)["text"]
    r = interpretation(analysis(compared=False), use_llm=False)
    assert "could not be compared" in r["text"] and "fail" in r["text"]


def test_good_llm_text_is_used():
    calls = []

    def fake(model, prompt):
        calls.append((model, prompt))
        return "The scan shows a 2.9 mm outward change near the right cheek, above the 0.6 mm noise floor."

    r = interpretation(analysis(), use_llm=True, generate=fake)
    assert r["text"].startswith("The scan shows") and "numbers checked" in r["source"]
    assert len(calls) == 1 and "2.9" in calls[0][1]                  # the prompt carried the numbers


def test_the_pdf_paragraph_gets_the_claim_checks_found_by_ask():
    a = analysis()
    real = interpretation(a, use_llm=True, generate=lambda m, p: "The 2.9 mm change near the right cheek is real.")
    assert real["source"] == "template" and "called a change real" in real["note"]


def test_llm_text_with_a_wrong_number_is_discarded():
    r = interpretation(analysis(), use_llm=True, generate=lambda model, prompt: "A change of 4.2 mm was found.")
    assert r["source"] == "template" and "4.2" not in r["text"]
    assert "discarded" in r["note"]


def test_3d_is_a_word_not_a_number_but_a_real_number_next_to_it_still_counts():
    assert numbers_in("two 3D and 2D scans, 2.9 mm, 12 mm, 3.0 mm.") == [2.9, 12.0, 3.0]


def test_note_lists_every_model_that_failed():
    def boom(model, prompt):
        raise RuntimeError(f"down {model}")
    note = interpretation(analysis(), use_llm=True, generate=boom)["note"]
    assert note.count("not available") >= 2 and "template sentence was used" in note


def test_a_change_and_a_noise_floor_that_would_print_alike_get_a_second_decimal():
    """Found with the language model on: 2.54 mm 'above the noise floor of 2.5 mm' looked like a contradiction
    (floor 2.47 mm), and the model called the 2.5 mm change 'within the noise floor'."""
    from src.ai.numbers import change_decimals
    a = analysis(floor=2.47)
    a["change"]["outward"].update(mm=2.54, above_floor=True)
    a["change"]["inward"].update(mm=2.4, above_floor=False)
    assert change_decimals(a["change"]) == 2
    t = interpretation(a, use_llm=False)["text"]
    assert "2.54 mm near the right cheek, above the noise floor of 2.47 mm" in t and "2.40 mm near the chin" in t
    assert "largest outward change: 2.54 mm" in " ".join(facts(a)) and "noise floor: 2.47 mm" in " ".join(facts(a))
    # the claim check follows the printed values: 2.54 is above, 2.40 within, and a text that swaps them is refused
    good = "The 2.54 mm change is above the noise floor of 2.47 mm."
    assert "numbers checked" in interpretation(a, use_llm=True, generate=lambda m, p: good)["source"]
    bad = "The 2.54 mm change is within the noise floor of 2.47 mm."
    assert "discarded" in interpretation(a, use_llm=True, generate=lambda m, p: bad)["note"]
    assert change_decimals(analysis()["change"]) == 1 and change_decimals(None) == 1          # normal reports: as before


def test_llm_text_with_right_numbers_but_a_wrong_noise_floor_claim_is_discarded():
    lie = "The inward change of 0.4 mm near the chin is above the noise floor."        # 0.4 is within 0.6
    r = interpretation(analysis(), use_llm=True, generate=lambda model, prompt: lie)
    assert r["source"] == "template" and "0.4 mm change as above" in r["note"]
    lie = "The 2.9 mm outward change stays below the noise floor."
    assert "2.9 mm change as within" in interpretation(analysis(), use_llm=True, generate=lambda m, p: lie)["note"]
    # a sentence with both kinds of word cannot be attributed and is let through (known gap)
    mixed = "The 2.9 mm change is above the noise floor and the 0.4 mm change is within it."
    assert "numbers checked" in interpretation(analysis(), use_llm=True, generate=lambda m, p: mixed)["source"]
    # without a noise floor nothing can be claimed either way, so nothing is checked
    assert validate_text(lie, facts(analysis(floor=None)))[0]


def test_a_report_of_a_simulated_session_says_both_scans_are_simulated_and_names_the_hidden_change():
    from src.ai.report import limits
    a = analysis()
    a["session"] = {"preset": "poor scanner", "noise_mm": 0.6, "noise_kind": "smooth", "hole_radius_mm": 20.0,
                    "bump_mm": 3.0, "dent_mm": -2.0}
    a["floor_noise"] = {"mm": 0.6, "kind": "smooth"}                                       # the floor was measured with it
    text = " ".join(limits(a))
    assert "BOTH scans are SIMULATED" in text and "'poor scanner'" in text and "+3 mm on the subject's right cheek" in text
    assert "hole of 20 mm radius at the chin" in text and "smooth noise (0.6 mm per point)" in text
    # found by the UI test: if the floor on file was measured with the DEFAULT noise (the "Measure noise floor"
    # button on scan A), the report must say that, not claim the session's noise
    a["floor_noise"] = {"mm": 0.3, "kind": "independent"}
    text = " ".join(limits(a))
    assert "independent noise (0.3 mm per point)" in text and "0.6 mm per point" not in text
    assert "BOTH" not in " ".join(limits(analysis()))                                      # the one-mesh demo is unchanged


def test_no_ollama_falls_back_to_the_template_and_says_so():
    def down(model, prompt):
        raise ConnectionError("connection refused")

    r = interpretation(analysis(), use_llm=True, generate=down)
    assert r["source"] == "template" and "2.9 mm" in r["text"]
    assert "not available" in r["note"]


def test_llm_is_not_called_when_switched_off():
    def boom(model, prompt):
        raise AssertionError("must not be called")

    assert interpretation(analysis(), use_llm=False, generate=boom)["source"] == "template"


# ---- PDF -----------------------------------------------------------------------------------------
def test_pdf_is_written(tmp_path):
    a = analysis(tmp_path)
    pdf = write_pdf(a, interpretation(a, use_llm=False), tmp_path / "r.pdf")
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 3000


def test_the_field_moves_onto_the_first_scans_points_and_leaves_far_points_empty():
    from src.ai.report import field_on_first
    ref = o3d.geometry.TriangleMesh.create_sphere(radius=50, resolution=20)
    aligned = o3d.geometry.TriangleMesh(ref)
    n = len(ref.vertices)
    smoothed = np.arange(n, dtype=float)
    f = field_on_first(ref, aligned, smoothed)
    assert np.array_equal(f["values"], smoothed.astype(np.float32))           # same points: same values
    aligned.translate((0, 0, 1000))                                            # nothing near any more
    assert np.isnan(field_on_first(ref, aligned, smoothed)["values"]).all()


def test_pdf_without_a_noise_floor_shows_regions_without_volumes(tmp_path):
    a = analysis(tmp_path, floor=None)
    assert write_pdf(a, interpretation(a, use_llm=False), tmp_path / "nofloor.pdf").read_bytes().startswith(b"%PDF")


def test_pdf_is_written_even_when_the_scans_could_not_be_compared(tmp_path):
    a = analysis(compared=False)
    pdf = write_pdf(a, interpretation(a, use_llm=False), tmp_path / "fail.pdf")
    assert pdf.read_bytes().startswith(b"%PDF")


# ---- whole pipeline on the real head (skipped when the private mesh is missing) -------------------
@pytest.fixture(scope="module")
def head():
    return clean_mesh(load_mesh())


def test_demo_comparison_finds_the_simulated_changes(head, tmp_path):
    """Demo later scan = the head with +3 mm on the subject's right cheek and -2 mm on the left.

    The size is read from the field averaged over a ~7 mm patch (so it can be compared with the noise
    floor), which reads a 20 mm wide cosine bump about 16% low: 3 mm -> ~2.5 mm, 2 mm -> ~1.7 mm."""
    png = tmp_path / "m5.png"
    a = compare_scans(head, demo_later_scan(head), heatmap_png=png, noise_floor_mm=0.62)
    # the noise-kind check depends on the git-ignored trained network (without it the hand rule may warn on this
    # demo: smoothness 0.41 against its limit 0.4, README); every other check must pass
    others = [c for c in a["quality"]["checks"] if c["name"] != "noise kind"]
    assert all(c["verdict"] == "pass" for c in others), a["quality"]["checks"]
    assert a["change"]["noise"]["smoothness"] < 0.55                 # independent noise, well below smooth (~0.7)
    out, inw = a["change"]["outward"], a["change"]["inward"]
    assert out["mm"] == pytest.approx(2.5, abs=0.3) and "right cheek" in out["where"] and out["above_floor"]
    assert inw["mm"] == pytest.approx(1.7, abs=0.3) and "left cheek" in inw["where"] and inw["above_floor"]
    # the volumes land in the right regions and read low but not far off: added 1.13 ml (+3 mm) and 0.76 ml (-2 mm)
    regions = {r["region"]: r for r in a["change"]["regions"]}
    assert max(regions.values(), key=lambda r: r["outward_ml"])["region"] == "right cheek"
    assert max(regions.values(), key=lambda r: r["inward_ml"])["region"] == "left cheek"
    assert 0.6 < regions["right cheek"]["outward_ml"] < 1.2 and 0.3 < regions["left cheek"]["inward_ml"] < 0.8
    assert png.exists()
    pdf = write_pdf(a, interpretation(a, use_llm=False), tmp_path / "demo.pdf")
    assert pdf.stat().st_size > 20000                                # the heatmap picture is inside


def test_a_failed_alignment_still_reports_that_the_faces_look_like_different_people(monkeypatch):
    """Two different heads fail to line up (UI test: residual 4.9 mm); the identity check must still speak."""
    from src.ai import report
    ball = o3d.geometry.TriangleMesh.create_sphere(radius=80.0, resolution=30)
    ball.compute_vertex_normals()
    monkeypatch.setattr(report, "icp_align", lambda *a, **k: (_ for _ in ()).throw(ValueError("alignment failed: 4.9 mm")))
    monkeypatch.setattr(report, "_landmark_table", lambda *a: (None, {"similarity": 0.2}))
    a = compare_scans(ball, ball)
    names = {c["name"]: c["verdict"] for c in a["quality"]["checks"]}
    assert names["alignment"] == "fail" and names["identity"] == "warn" and a["change"] is None


def test_scans_that_do_not_line_up_give_a_fail_report(head):
    turned = o3d.geometry.TriangleMesh(head)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("x", 90, degrees=True).as_matrix()
    turned.transform(T)
    a = compare_scans(head, turned)
    assert a["quality"]["verdict"] == "fail" and a["change"] is None
    align = next(c for c in a["quality"]["checks"] if c["name"] == "alignment")
    assert align["verdict"] == "fail" and "alignment failed" in align["reason"]
