"""Milestone 7 tests: the history tracker. Hand-made analyses and a temporary folder, so no mesh is
needed and the real data/history is never touched."""

import json
import sqlite3
from contextlib import closing

import numpy as np
import pytest
from PIL import Image

import config
from src.ai import history, history_store
from test_report import analysis


@pytest.fixture(autouse=True)
def temp_history_dir(tmp_path, monkeypatch):
    monkeypatch.setitem(config.HISTORY, "dir", tmp_path / "history")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")          # deleting a person removes their figure


def add(subject, analysis, when=None):
    """history.add_entry for a person who agreed (the consent rule has its own tests below)."""
    return history.add_entry(subject, analysis, when, consent_date="2026-01-01")


def scan(file, compared=True):
    a = analysis(compared=compared)
    a["later"]["file"] = file
    return a


def test_the_history_is_one_sqlite_database_with_searchable_columns():
    assert history_store.subjects() == [] and not history_store.db_path().exists()   # nothing saved: no empty database
    add("bert", scan("b.ply"), "2026-02-01")
    add("anna", scan("a.ply"), "2026-01-01")
    assert history_store.subjects() == ["anna", "bert"]
    with closing(sqlite3.connect(history_store.db_path())) as con:                    # any SQLite tool can read it
        rows = con.execute("SELECT subject, when_date, second_scan, outward_mm FROM entries ORDER BY subject").fetchall()
    assert [r[:3] for r in rows] == [("anna", "2026-01-01", "a.ply"), ("bert", "2026-02-01", "b.ply")]
    assert rows[0][3] == scan("a.ply")["change"]["outward"]["mm"]


def test_a_new_person_is_only_stored_with_their_consent_date():
    with pytest.raises(history.HistoryError, match="only stored after they agreed"):
        history.add_entry("dora", scan("a.ply"), "2026-01-01")
    assert history_store.subjects() == []                                             # nothing was stored
    with pytest.raises(history.HistoryError, match="YYYY-MM-DD"):
        history.add_entry("dora", scan("a.ply"), "2026-01-01", consent_date="yesterday")
    history.add_entry("dora", scan("a.ply"), "2026-01-01", consent_date="2025-12-20")
    history.add_entry("dora", scan("b.ply"), "2026-02-01")                            # already stored: no question
    assert history_store.consent_date("dora") == "2025-12-20" and history_store.consent_date("nobody") is None


def test_a_person_can_be_exported_and_deleted_completely(tmp_path):
    add("anna", scan("a.ply"), "2026-01-01")
    add("anna", scan("b.ply"), "2026-02-01")
    add("bert", scan("c.ply"), "2026-01-01")
    csv_file = tmp_path / "anna.csv"
    assert history_store.export_csv("anna", csv_file) == 2
    rows = csv_file.read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("subject,first_scan,consent_date,when") and rows[1].startswith("anna,") and len(rows) == 3
    assert rows[0].endswith("region_volumes_ml,landmark_difference_mm")
    assert "right cheek" in rows[1] and "mouth width" in rows[1]                     # every stored number is exported
    backup = config.HISTORY["dir"] / "anna.json"                                       # an old JSON backup and a figure
    backup.write_text("{}")
    figure = config.RESULTS_DIR / "history_anna.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    figure.write_text("png")
    removed = history_store.delete_person("anna")
    assert removed[0] == "2 entries from the database" and not backup.exists() and not figure.exists()
    assert history.load("anna") is None and history_store.subjects() == ["bert"]      # bert is untouched
    with pytest.raises(history.HistoryError, match="no history"):
        history_store.export_csv("anna", csv_file)


def test_change_fields_are_kept_for_the_time_lapse_and_deleted_with_the_person():
    from src.viewer import timelapse
    rng = np.random.default_rng(1)
    points = rng.normal(0, 80, (300, 3)).astype(np.float32)
    for when, bump in (("2026-02-01", 1.0), ("2026-01-01", 0.0), ("2026-03-01", 2.0)):
        a = scan(f"{when}.ply")
        a["field"] = {"points": points, "values": np.where(points[:, 0] > 50, bump, 0.0).astype(np.float32)}
        a["field"]["values"][:5] = np.nan                                        # off the head
        add("anna", a, when)
    add("anna", scan("failed.ply", compared=False), "2026-04-01")             # no field: left out, not an error
    rerun = scan("2026-03-01.ply", compared=False)                             # March again, now it fails to line up:
    add("anna", rerun, "2026-03-01")
    assert [e["when"] for e, _ in history_store.load_fields("anna")[1]] == ["2026-01-01", "2026-02-01"]   # old map gone
    a = scan("2026-03-01.ply")
    a["field"] = {"points": points, "values": np.where(points[:, 0] > 50, 2.0, 0.0).astype(np.float32)}
    a["field"]["values"][:5] = np.nan
    add("anna", a, "2026-03-01")                                               # and back
    first, frames = history_store.load_fields("anna")
    assert np.array_equal(first, points) and [e["when"] for e, _ in frames] == ["2026-01-01", "2026-02-01", "2026-03-01"]
    assert np.nanmax(frames[2][1]) == 2.0 and np.isnan(frames[2][1][:5]).all()
    gif, png = timelapse.run("anna")
    with Image.open(gif) as im:                      # closed again: Windows cannot delete an open file
        assert im.n_frames == 3 and png.exists()
    removed = history_store.delete_person("anna")
    assert not gif.exists() and not png.exists() and not history_store.fields_dir("anna").exists()
    assert any("fields" in r for r in removed)
    with pytest.raises(history.HistoryError, match="no saved change fields"):
        timelapse.run("anna")


def test_a_database_from_before_consent_gets_the_column_without_losing_anyone():
    import sqlite3 as sq
    db = history_store.db_path()
    db.parent.mkdir(parents=True)
    with closing(sq.connect(db)) as con, con:                                          # the first version's tables
        con.execute("CREATE TABLE people (subject TEXT PRIMARY KEY, reference TEXT NOT NULL)")
        con.execute("INSERT INTO people VALUES ('old', 'first.ply')")
    assert history_store.subjects() == ["old"] and history_store.consent_date("old") is None


def test_old_json_histories_are_read_in_once_and_the_files_are_kept():
    old = {"subject": "carla", "reference": analysis()["reference"]["file"],
           "entries": [history.entry_from(scan("x.ply"), "2025-12-01")]}
    folder = config.HISTORY["dir"]
    folder.mkdir(parents=True)
    (folder / "carla.json").write_text(json.dumps(old))
    assert history_store.subjects() == ["carla"]                                      # read into the new database
    assert history.load("carla") == old and (folder / "carla.json").exists()          # same content, file kept as backup
    assert len(add("carla", scan("y.ply"), "2026-01-01")["entries"]) == 2


def test_entries_are_kept_in_date_order_and_a_repeated_scan_is_replaced():
    add("anna", scan("march.ply"), "2026-03-01")
    january = scan("january.ply")
    january["landmarks"]["rows"].append({"name": "nose to chin", "difference_mm": -35.0,
                                         "note": "not usable on this mesh (jitter too large)"})
    add("anna", january, "2026-01-01")                        # the unusable distance is dropped
    h = add("anna", scan("march.ply"), "2026-03-01")          # analysed again: replaces
    assert [(e["when"], e["second_scan"]) for e in h["entries"]] == [("2026-01-01", "january.ply"),
                                                                     ("2026-03-01", "march.ply")]
    assert history.load("anna") == h                                        # what was saved is what comes back
    e = h["entries"][0]
    assert e["outward"] == {"mm": 2.9, "where": "near the right cheek", "above_floor": True}
    assert e["landmark_difference_mm"] == {"mouth width": 0.7}
    assert history.load("nobody") is None
    # another visit whose file happens to have the same name is kept, never overwritten
    assert len(add("anna", scan("march.ply"), "2026-05-01")["entries"]) == 3


def test_a_different_first_scan_or_a_bad_name_is_refused():
    add("anna", scan("b.ply"), "2026-01-01")
    other = scan("c.ply")
    other["reference"]["file"] = "another_first_scan.ply"
    with pytest.raises(ValueError, match="different first scans"):
        add("anna", other, "2026-02-01")
    assert len(history.load("anna")["entries"]) == 1                        # the refused entry was not saved
    with pytest.raises(history.HistoryError, match="different first scans"):        # the early check of report.run
        history.open_history("anna", "another_first_scan.ply")
    for bad in ("..\\x", "a/b", "", None):
        with pytest.raises(ValueError, match="subject name"):
            add(bad, scan("b.ply"))
    with pytest.raises(ValueError):
        add("anna", scan("d.ply"), "16-11-2026")              # not YYYY-MM-DD


def test_table_does_not_call_a_change_noise_when_no_noise_floor_was_measured():
    unmeasured = scan("a.ply")
    unmeasured["change"]["noise_floor_mm"] = None
    unmeasured["change"]["outward"]["above_floor"] = False                 # what compare_scans stores without a floor
    h = add("anna", unmeasured, "2026-01-01")
    line = history.table(h)[0]
    assert "(noise)" not in line and "no noise floor measured" in line


def test_the_history_command_gives_a_message_not_a_traceback_for_a_bad_name(monkeypatch):
    monkeypatch.setattr("sys.argv", ["history", "..\\x"])
    with pytest.raises(SystemExit) as e:
        history.main()
    assert "subject name" in str(e.value)


def test_trend_paragraph_uses_the_llm_only_when_its_numbers_are_the_stored_ones():
    add("anna", scan("a.ply"), "2026-01-01")
    one = history.trend_paragraph(history.load("anna"), use_llm=True, generate=lambda m, p: 1 / 0)
    assert "no series" in one["text"] and one["source"] == "template"       # one scan: the model is not asked
    later = scan("b.ply")
    later["change"]["outward"]["mm"] = 4.1
    add("anna", later, "2026-02-01")
    h = add("anna", scan("c.ply", compared=False), "2026-03-01")
    t = history.trend_paragraph(h, use_llm=False)
    assert "from 2.9 mm to 4.1 mm" in t["text"] and "2 of 2 scans" in t["text"] and "1 scan(s) could not" in t["text"]
    good = history.trend_paragraph(h, use_llm=True, generate=lambda m, p: "The outward change rose from 2.9 mm to 4.1 mm.")
    assert good["text"].startswith("The outward change rose") and "numbers checked" in good["source"]
    bad = history.trend_paragraph(h, use_llm=True, generate=lambda m, p: "The change grew by 1.2 mm.")
    assert bad["source"] == "template" and "discarded" in bad["note"]
    # right numbers, wrong claim (what the real model wrote in its first run): 0.4 mm is within the floor
    lie = history.trend_paragraph(h, use_llm=True, generate=lambda m, p: "Changes of 2.9 mm, 4.1 mm and 0.4 mm were all above the noise floor.")
    assert lie["source"] == "template" and "0.4 mm change as above" in lie["note"]


def test_a_failed_comparison_is_kept_as_a_gap_and_the_figure_is_drawn(tmp_path):
    add("anna", scan("ok.ply"), "2026-01-01")
    h = add("anna", scan("bad.ply", compared=False), "2026-02-01")
    assert h["entries"][1]["outward"] is None and h["entries"][1]["verdict"] == "fail"
    assert "could not be compared" in history.table(h)[1]
    assert "most volume: right cheek 0.84 ml" in history.table(h)[0]          # the region volumes are kept
    assert h["entries"][0]["regions"][0] == {"region": "right cheek", "outward_ml": 0.84, "inward_ml": 0.0}
    assert history.save_trend(h, tmp_path / "trend.png").stat().st_size > 5000
