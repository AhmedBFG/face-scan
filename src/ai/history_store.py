"""Where the history of each person is kept: one SQLite database, data/history/history.db.

SQLite is part of Python (the sqlite3 module): nothing to install, no server, the whole database is one file.
The folder is inside data/, which git ignores: the records hold face measurements of a person and must never
be committed. Two tables:

  people   subject (key), reference        the FIRST scan every entry of this person is measured against
           consent_date                    the day the person agreed to be scanned and stored (NULL = not
                                           recorded: only people from before consent was asked for)
  entries  subject, when_date, second_scan, verdict, outward_mm, inward_mm, noise_floor_mm, entry
           key = (subject, second_scan, when_date): the same later scan on the same date replaces its entry

`entry` holds the whole record as JSON (src/ai/history.py entry_from decides what is in it); the other columns
repeat its main numbers, so the database can be searched with any SQLite tool (for example DB Browser for
SQLite) without reading JSON, e.g. SELECT subject, when_date, outward_mm FROM entries WHERE outward_mm > 2.

Before the database, every person was one JSON file in the same folder. When the database is created those
files are read into it once; they are left where they are, as a backup, and not read again.

Privacy (these are face measurements of real people, biometric data):
  * a new person is only stored together with the date they agreed (src/ai/history.py open_history refuses
    otherwise); consent is a statement typed by the operator, nothing here can check it;
  * every comparison's change field is kept next to the database (data/history/fields/<person>/, numpy files,
    with the first scan's points: the shape of the face) for the time-lapse;
  * delete_person removes everything this project keeps under the person's NAME: their rows, their old JSON
    backup, their change fields, their trend figure and their time-lapse. PDF reports are named after scan FILES, not people, so they stay: the
    operator is told to remove those by hand;
  * export_csv writes one person's records to a file they can take with them.

Kept separate from src/ai/history.py so that the desktop window can list the people without importing
matplotlib. No measuring and no plotting happens here.
"""
import csv
import json
import re
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    subject      TEXT PRIMARY KEY,
    reference    TEXT NOT NULL,
    consent_date TEXT
);
CREATE TABLE IF NOT EXISTS entries (
    subject        TEXT NOT NULL REFERENCES people(subject),
    when_date      TEXT NOT NULL,
    second_scan    TEXT NOT NULL,
    verdict        TEXT,
    outward_mm     REAL,
    inward_mm      REAL,
    noise_floor_mm REAL,
    entry          TEXT NOT NULL,
    PRIMARY KEY (subject, second_scan, when_date)
);
"""


class HistoryError(ValueError):
    """An entry was refused: bad subject name, bad date, or a different first scan."""


def check_subject(subject):
    """`subject` if it is a usable name. Only letters, digits, - and _: the name also becomes the file name of
    the trend figure (results/history_<subject>.png), so '..\\\\x' must not be able to point outside a folder."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", subject or ""):
        raise HistoryError(f"subject name {subject!r}: use only letters, digits, '-' and '_'")
    return subject


def db_path():
    return Path(config.HISTORY["dir"]) / config.HISTORY["db_file"]


def _connect():
    """An open connection; the tables are made, and the old JSON files read in, the first time."""
    db = db_path()
    new = not db.exists()
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    if "consent_date" not in [c[1] for c in con.execute("PRAGMA table_info(people)")]:
        with con:                                       # a database from before consent was asked for: add the column
            con.execute("ALTER TABLE people ADD COLUMN consent_date TEXT")
    if new:
        with con:                                       # one transaction: all old files or none
            for f in sorted(db.parent.glob("*.json")):
                h = json.loads(f.read_text())          # a damaged file stops here instead of being skipped
                for e in h["entries"]:
                    _put(con, h["subject"], h["reference"], e)
    return con


def _put(con, subject, reference, entry, consent_date=None):
    con.execute("INSERT OR IGNORE INTO people (subject, reference, consent_date) VALUES (?, ?, ?)",
                (subject, reference, consent_date))
    num = lambda part: entry[part] and entry[part]["mm"]
    con.execute("INSERT OR REPLACE INTO entries VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (subject, entry["when"], entry["second_scan"], entry["verdict"], num("outward"), num("inward"),
                 entry["noise_floor_mm"], json.dumps(entry)))


def load(subject):
    """{subject, reference, entries} with the entries in date order, or None when this person has no history."""
    check_subject(subject)
    with closing(_connect()) as con:
        row = con.execute("SELECT reference FROM people WHERE subject = ?", (subject,)).fetchone()
        if row is None:
            return None
        # rowid second: an entry that was replaced gets a new rowid, so it sorts after the others of its day,
        # as it did in the JSON version
        rows = con.execute("SELECT entry FROM entries WHERE subject = ? ORDER BY when_date, rowid", (subject,))
        return {"subject": subject, "reference": row[0], "entries": [json.loads(e) for (e,) in rows]}


def save_entry(subject, reference, entry, consent_date=None):
    """Store one entry (it replaces an entry of the same later scan and date). The caller has checked that
    `reference` is this person's first scan and that a new person comes with a consent date (src/ai/history.py
    open_history); `consent_date` is only stored for a new person."""
    check_subject(subject)
    with closing(_connect()) as con, con:              # `with con` commits, or rolls back on an error
        _put(con, subject, reference, entry, consent_date)


def consent_date(subject):
    """The day `subject` agreed to be stored (YYYY-MM-DD), or None: not recorded, or no such person."""
    check_subject(subject)
    with closing(_connect()) as con:
        row = con.execute("SELECT consent_date FROM people WHERE subject = ?", (subject,)).fetchone()
    return row and row[0]


def fields_dir(subject):
    """data/history/fields/<subject>/: the change field of every saved comparison, for the time-lapse."""
    return Path(config.HISTORY["dir"]) / config.HISTORY["fields_dir"] / check_subject(subject)


def _field_file(subject, entry):
    # one file per entry key (date + second scan); characters a file name cannot hold become "_"
    return fields_dir(subject) / f"{entry['when']}__{re.sub(r'[^A-Za-z0-9._+-]', '_', entry['second_scan'])}.npy"


def save_field(subject, entry, field):
    """Keep one comparison's change field on the first scan's points (report.field_on_first). The points are
    saved once per person: every entry of a person has the same first scan. float16: 0.001 mm steps at 2 mm,
    half the size of float32. `field` None (the scans could not be lined up) removes this entry's old field."""
    if field is None:
        _field_file(subject, entry).unlink(missing_ok=True)
        return
    d = fields_dir(subject)
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "first_scan_points.npy").exists():
        np.save(d / "first_scan_points.npy", np.asarray(field["points"], dtype=np.float32))
    np.save(_field_file(subject, entry), np.asarray(field["values"], dtype=np.float16))


def load_fields(subject):
    """(first-scan points, [(entry, values), ...] in date order) for the entries that have a saved field;
    (None, []) when there are none (entries made before the time-lapse existed have no field)."""
    h, points = load(subject), fields_dir(subject) / "first_scan_points.npy"
    if h is None or not points.exists():
        return None, []
    frames = [(e, np.load(f).astype(np.float32)) for e in h["entries"] if (f := _field_file(subject, e)).exists()]
    return np.load(points), frames


def delete_person(subject):
    """Remove everything kept under this name: the rows, the old JSON backup (or the database would read it in
    again if it is ever rebuilt), the saved change fields (they include the first scan's points: the shape of
    the face), the trend figure and the time-lapse. Returns what was removed, for the operator to read."""
    check_subject(subject)
    with closing(_connect()) as con, con:
        n = con.execute("DELETE FROM entries WHERE subject = ?", (subject,)).rowcount
        con.execute("DELETE FROM people WHERE subject = ?", (subject,))
    removed = [f"{n} entries from the database"]
    results = Path(config.RESULTS_DIR)
    for f in (db_path().parent / f"{subject}.json", results / f"history_{subject}.png",
              results / f"timelapse_{subject}.gif", results / f"timelapse_{subject}.png"):
        if f.exists():
            f.unlink()
            removed.append(str(f))
    if fields_dir(subject).exists():
        shutil.rmtree(fields_dir(subject))
        removed.append(str(fields_dir(subject)))
    return removed


CSV_COLUMNS = ("subject", "first_scan", "consent_date", "when", "second_scan", "simulated", "verdict",
               "outward_mm", "outward_where", "outward_above_floor", "inward_mm", "inward_where", "inward_above_floor",
               "noise_floor_mm", "alignment_rmse_mm", "identity_similarity",
               # every number of an entry, so the export really holds all of it: written as JSON text in one cell
               "region_volumes_ml", "landmark_difference_mm")


def export_csv(subject, path):
    """One person's records as a CSV file (opens in Excel), one row per comparison. Returns the number of rows.
    The change maps of the time-lapse (fields_dir) are point data, not a table, and are not in it."""
    h = load(subject)
    if h is None:
        raise HistoryError(f"no history for {subject!r}")
    consent = consent_date(subject)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for e in h["entries"]:
            part = lambda name, key: e[name] and e[name][key]
            w.writerow([subject, h["reference"], consent, e["when"], e["second_scan"], e["simulated"], e["verdict"],
                        part("outward", "mm"), part("outward", "where"), part("outward", "above_floor"),
                        part("inward", "mm"), part("inward", "where"), part("inward", "above_floor"),
                        e["noise_floor_mm"], e["alignment_rmse_mm"], e.get("identity_similarity"),
                        json.dumps({r["region"]: {"out": r["outward_ml"], "in": r["inward_ml"]}
                                    for r in e.get("regions") or []}),
                        json.dumps(e.get("landmark_difference_mm") or {})])
    return len(h["entries"])


def subjects():
    """The names of everyone with a history, sorted."""
    if not db_path().exists() and not any(db_path().parent.glob("*.json")):
        return []                                       # nothing saved yet: do not create an empty database
    with closing(_connect()) as con:
        return [s for (s,) in con.execute("SELECT subject FROM people ORDER BY subject")]
