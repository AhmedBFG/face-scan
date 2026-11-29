"""Folder mode (src/ai/folder.py): which scan is the baseline, where the dates come from, and that every later
scan ends up in the person's history. The comparison itself is replaced by a stand-in (it has its own tests in
test_report.py), so no mesh is loaded and the real data/history is never touched."""
import os
from datetime import datetime
from pathlib import Path

import pytest

import config
from src.ai import folder, history, report
from src.ai.history_store import HistoryError
from src.viewer import validation_figure
from test_report import analysis


@pytest.fixture(autouse=True)
def temp_dirs(tmp_path, monkeypatch):
    monkeypatch.setitem(config.HISTORY, "dir", tmp_path / "history")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")


def make(folder_path, *names):
    folder_path.mkdir(exist_ok=True)
    for n in names:
        (folder_path / n).write_text("")
    return folder_path


def test_the_earliest_scan_is_the_baseline_and_dates_come_from_the_names(tmp_path):
    d = make(tmp_path / "anna", "anna_2026-03-01.ply", "anna_2026-01-15.ply", "visit 2026-02-01.obj",
             "anna_2026-03-01.sim.json", "notes.txt")
    undated = d / "old.stl"
    undated.write_text("")
    os.utime(undated, (datetime(2025, 12, 24).timestamp(),) * 2)                 # the file's own date: 2025-12-24
    plan = folder.plan(d)
    assert [(p.name, when, named) for p, when, named in plan] == [
        ("old.stl", "2025-12-24", False), ("anna_2026-01-15.ply", "2026-01-15", True),
        ("visit 2026-02-01.obj", "2026-02-01", True), ("anna_2026-03-01.ply", "2026-03-01", True)]


def test_a_folder_that_cannot_make_a_history_is_refused(tmp_path):
    with pytest.raises(HistoryError, match="at least two scans"):
        folder.plan(make(tmp_path / "one", "a_2026-01-01.ply", "readme.txt"))
    with pytest.raises(HistoryError, match="YYYY-MM-DD"):
        folder.plan(make(tmp_path / "bad", "a_2026-01-01.ply", "b_2026-13-40.ply"))    # not a real day
    with pytest.raises(HistoryError, match="not a folder"):
        folder.plan(tmp_path / "missing")


def fake_report(calls):
    def run(ref, later, use_llm=None, subject=None, when=None, consent_date=None):
        calls.append((Path(ref).name, Path(later).name, when))
        a = analysis()
        a["reference"]["file"], a["later"]["file"] = Path(ref).name, Path(later).name
        history.add_entry(subject, a, when, consent_date)
        return a, Path("x.pdf")
    return run


def test_every_later_scan_is_compared_with_the_first_and_added_to_the_history(tmp_path, monkeypatch):
    d = make(tmp_path / "anna", "anna_2026-02-01.ply", "anna_2026-01-01.ply", "anna_2026-03-01.ply")
    calls, floors = [], []
    monkeypatch.setattr(report, "run", fake_report(calls))
    monkeypatch.setattr(folder, "_has_floor", lambda first: False)
    monkeypatch.setattr(validation_figure, "run", lambda mesh: floors.append(Path(mesh).name) or {"noise_floor_mm": 0.5})
    lines = []
    h, png = folder.run(d, "anna", use_llm=False, log=lines.append, consent_date="2026-01-01")
    assert floors == ["anna_2026-01-01.ply"]                                       # the missing floor was measured first
    assert calls == [("anna_2026-01-01.ply", "anna_2026-02-01.ply", "2026-02-01"),
                     ("anna_2026-01-01.ply", "anna_2026-03-01.ply", "2026-03-01")]
    assert [e["when"] for e in h["entries"]] == ["2026-02-01", "2026-03-01"] and h["reference"] == "anna_2026-01-01.ply"
    assert png.exists() and any("2 entries" in line for line in lines)


def test_a_person_measured_against_another_first_scan_is_refused_before_any_work(tmp_path, monkeypatch):
    d = make(tmp_path / "anna", "anna_2026-01-01.ply", "anna_2026-02-01.ply")
    a = analysis()
    a["reference"]["file"] = "some_other_first_scan.ply"
    history.add_entry("anna", a, "2025-06-01", consent_date="2025-06-01")
    calls = []
    monkeypatch.setattr(report, "run", fake_report(calls))
    with pytest.raises(HistoryError, match="different first scans"):
        folder.run(d, "anna", use_llm=False, log=lambda line: None)
    with pytest.raises(HistoryError, match="only stored after they agreed"):      # a new person without consent
        folder.run(d, "bert", use_llm=False, log=lambda line: None)
    assert calls == []
