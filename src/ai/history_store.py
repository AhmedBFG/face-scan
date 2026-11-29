"""Where the history of each person is kept: one SQLite database, data/history/history.db.

SQLite is part of Python (the sqlite3 module): nothing to install, no server, the whole database is one file.
The folder is inside data/, which git ignores: the records hold face measurements of a person and must never
be committed. Two tables:

  people   subject (key), reference        the FIRST scan every entry of this person is measured against
  entries  subject, when_date, second_scan, verdict, outward_mm, inward_mm, noise_floor_mm, entry
           key = (subject, second_scan, when_date): the same later scan on the same date replaces its entry

`entry` holds the whole record as JSON (src/ai/history.py entry_from decides what is in it); the other columns
repeat its main numbers, so the database can be searched with any SQLite tool (for example DB Browser for
SQLite) without reading JSON, e.g. SELECT subject, when_date, outward_mm FROM entries WHERE outward_mm > 2.

Before the database, every person was one JSON file in the same folder. When the database is created those
files are read into it once; they are left where they are, as a backup, and not read again.

Kept separate from src/ai/history.py so that the desktop window can list the people without importing
matplotlib. No measuring and no plotting happens here.
"""
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    subject   TEXT PRIMARY KEY,
    reference TEXT NOT NULL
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
    if new:
        with con:                                       # one transaction: all old files or none
            for f in sorted(db.parent.glob("*.json")):
                h = json.loads(f.read_text())          # a damaged file stops here instead of being skipped
                for e in h["entries"]:
                    _put(con, h["subject"], h["reference"], e)
    return con


def _put(con, subject, reference, entry):
    con.execute("INSERT OR IGNORE INTO people (subject, reference) VALUES (?, ?)", (subject, reference))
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


def save_entry(subject, reference, entry):
    """Store one entry (it replaces an entry of the same later scan and date). The caller has checked that
    `reference` is this person's first scan (src/ai/history.py open_history)."""
    check_subject(subject)
    with closing(_connect()) as con, con:              # `with con` commits, or rolls back on an error
        _put(con, subject, reference, entry)


def subjects():
    """The names of everyone with a history, sorted."""
    if not db_path().exists() and not any(db_path().parent.glob("*.json")):
        return []                                       # nothing saved yet: do not create an empty database
    with closing(_connect()) as con:
        return [s for (s,) in con.execute("SELECT subject FROM people ORDER BY subject")]
