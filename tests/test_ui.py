"""UI tests: the pure helpers always, the window itself only when a display exists."""
import tkinter

import pytest

import config
from src.ui.app import (App, compare_args, format_floor, format_report, history_args, summary_file, tail,
                        validation_args)

SECTION = {
    "simulated": True, "interpretation": "The largest outward change is 2.4 mm.", "interpretation_source": "template",
    "interpretation_note": "The Gemini API was not available.",
    "quality": {"verdict": "warn", "checks": [{"scan": "first scan", "name": "noise", "verdict": "warn", "reason": "rough"}]},
    "change": {"noise_floor_mm": 0.6, "outward": {"mm": 2.43, "where": "near the right cheek", "above_floor": True},
               "inward": {"mm": 0.4, "where": "near the chin", "above_floor": False}},
}


def test_compare_args_blank_fields_mean_default_mesh_and_simulated_change():
    assert compare_args("", "", True, "", "") == ["-m", "src.ai.report", str(config.DEFAULT_MESH)]


def test_compare_args_all_options():
    a = compare_args("a.ply", "b.ply", False, "anna", "2026-03-01")
    assert a == ["-m", "src.ai.report", "a.ply", "b.ply", "--no-llm", "--subject", "anna", "--date", "2026-03-01"]
    assert "--date" not in compare_args("a.ply", "b.ply", True, "", "2026-03-01")      # a date needs a person


def test_history_args():
    assert history_args("anna", False, False) == ["-m", "src.ai.history", "anna"]
    assert history_args("", True, True) == ["-m", "src.ai.history", "--demo", "--llm"]


def test_summary_file_follows_the_first_scan_name():
    assert summary_file("data/x/anna_a.ply") == config.RESULTS_DIR / "anna_a" / "summary.json"
    assert summary_file("") == config.RESULTS_DIR / config.DEFAULT_MESH.stem / "summary.json"


def test_format_report_shows_verdict_changes_noise_label_and_the_simulated_warning():
    t = format_report(SECTION)
    assert "Scan quality: WARN" in t and "2.4 mm near the right cheek" in t
    assert "0.4 mm near the chin  (within the noise)" in t and "SIMULATED" in t and "not available" in t


def test_format_report_without_alignment_or_noise_floor():
    t = format_report({**SECTION, "change": None, "simulated": False, "interpretation_note": None})
    assert "could not be lined up" in t and "SIMULATED" not in t
    unknown = format_report({**SECTION, "change": {**SECTION["change"], "noise_floor_mm": None}})
    assert "not measured yet" in unknown
    # without a noise floor a change is neither "within the noise" nor above it: the window must not claim it
    assert "within the noise" not in unknown and "no noise floor to judge it" in unknown


def test_validation_args_and_the_noise_floor_text():
    assert validation_args("a.ply") == ["-m", "src.viewer.validation_figure", "a.ply"]
    assert validation_args("")[-1] == str(config.DEFAULT_MESH)
    t = format_floor({"noise_floor_mm": 0.327, "noise_repeats": 20, "smallest_height_always_found_mm": 1.0,
                      "settings": {"sensor_noise_mm": 0.3},
                      "per_height": {"1": {"detected": 12, "n": 12}, "2": {"detected": 11, "n": 12}}})
    assert "Noise floor: 0.33 mm" in t and "SIMULATED (0.3 mm per point, independent)" in t
    assert "1 mm: 12 of 12" in t and "2 mm: 11 of 12" in t and "always found: 1 mm" in t
    nothing = format_floor({"noise_floor_mm": 2.0, "noise_repeats": 20, "settings": {"sensor_noise_mm": 1.0},
                            "smallest_height_always_found_mm": None, "per_height": {}})
    assert "none of the heights" in nothing


def test_tail_keeps_the_last_lines():
    assert tail("\n".join(str(i) for i in range(30)), 3) == "27\n28\n29"


def test_window_builds_and_runs_its_buttons_without_crashing():
    try:
        app = App()
    except tkinter.TclError:
        pytest.skip("no display")
    try:
        app.update()
        app._set_busy(True, "x")
        assert str(app.run_btn["state"]) == "disabled"
        app._set_busy(False)
        assert str(app.run_btn["state"]) == "normal" and str(app.pdf_btn["state"]) == "disabled"
        app.show_history()                                  # no person chosen: a message, no process
        assert "Choose or type" in app.history_text.get("1.0", "end")
        app.pdf = "old.pdf"                                 # a failed run must not leave the earlier PDF openable
        app.pdf_btn.configure(state="normal")
        app._summary = None
        app._compare_done((1, "", "mesh not found: x"))
        assert app.pdf is None and str(app.pdf_btn["state"]) == "disabled"
        assert "mesh not found" in app.compare_text.get("1.0", "end")
    finally:
        app.destroy()
