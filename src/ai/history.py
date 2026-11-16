"""History tracker (milestone 7, stretch): keep the result of every comparison of one person and
show how the change developed over time.

    face3d\\Scripts\\python.exe -m src.ai.report first_mm.ply later_mm.ply --subject anna --date 2026-11-16
    face3d\\Scripts\\python.exe -m src.ai.history anna          # table + results/history_anna.png
    face3d\\Scripts\\python.exe -m src.ai.history --demo        # simulated series on head_mm.ply (~1 min)

Storage: one JSON file per person, data/history/<subject>.json (config.HISTORY). JSON and not SQLite
because a history is a few dozen small records: it needs no queries, and a text file can be opened
and checked by hand. The folder is inside data/, which git ignores: the records hold face
measurements of a person and must never be committed.

Every entry is one comparison of a later scan against the SAME first scan (the baseline). Only then
do the numbers form a series: a history refuses an entry measured against a different first scan.
Analysing the same later scan again with the same date replaces its entry instead of adding a second
one. The date is part of the rule on purpose: two visits whose files happen to share a name must never
overwrite each other. So pass --date when a report is re-run on another day, or the point is doubled.

Limits: the tracker stores numbers, never meshes or pictures. The subject name is whatever was typed; the
identity check (src/ai/identity.py) only flags an entry whose face does not look like the first scan's.
A trend line through points that are within the noise floor is not a trend. Not a medical device.
"""

import argparse
import json
import os
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.viewer import plotting as P


class HistoryError(ValueError):
    """An entry was refused: bad subject name, bad date, or a different first scan."""


def history_path(subject):
    """data/history/<subject>.json. The name becomes a file name, so only letters, digits, - and _
    are allowed (a name like '..\\\\x' must not be able to write outside the folder)."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", subject or ""):
        raise HistoryError(f"subject name {subject!r}: use only letters, digits, '-' and '_'")
    return config.HISTORY["dir"] / f"{subject}.json"


def scan_date(when=None):
    """`when` as YYYY-MM-DD (default: today)."""
    try:
        return date.fromisoformat(when).isoformat() if when else date.today().isoformat()
    except (TypeError, ValueError):
        raise HistoryError(f"date {when!r}: write it as YYYY-MM-DD") from None


def open_history(subject, reference, when=None):
    """The person's history (a new, empty one if there is none), after every check that can refuse an
    entry. report.run calls it BEFORE the comparison, so a typing mistake stops at once and not after
    the PDF has been written."""
    scan_date(when)
    history = load(subject) or {"subject": subject, "reference": reference, "entries": []}
    if history["reference"] != reference:
        raise HistoryError(f"the history of {subject!r} is measured against {history['reference']}, not "
                           f"{reference}: changes against different first scans cannot be put in one series")
    return history


def entry_from(analysis, when=None):
    """The few numbers of one comparison (the dict report.compare_scans returns) worth keeping.
    `when` is the date of the SECOND scan as YYYY-MM-DD (default: today); it is what the time axis
    shows, so pass the scan date when the report is written later."""
    when = scan_date(when)
    change, lm = analysis["change"], analysis["landmarks"]
    face = next((c for c in analysis["quality"]["checks"] if c["name"] == "identity"), None)
    return {
        "when": when,
        "second_scan": analysis["later"]["file"],
        "simulated": analysis["simulated"],
        "verdict": analysis["quality"]["verdict"],
        "alignment_rmse_mm": analysis["alignment"] and analysis["alignment"]["rmse_mm"],
        # face recognition similarity to the first scan (src/ai/identity.py); None = not checked.
        # A mismatch is stored and flagged, not refused: on untextured renders it is weak evidence.
        "identity_similarity": face and face["value"],
        "identity_match": face and face["verdict"] == "pass",
        "noise_floor_mm": change and change["noise_floor_mm"],
        # None when the scans could not be lined up: the entry is kept so the gap is visible
        "outward": change and {k: change["outward"][k] for k in ("mm", "where", "above_floor")},
        "inward": change and {k: change["inward"][k] for k in ("mm", "where", "above_floor")},
        # a distance the report marked "not usable on this mesh" (jitter too large, e.g. nose-to-chin
        # under a beard) is left out: tens of mm of jitter would be read as a trend
        "landmark_difference_mm": {r["name"]: r["difference_mm"] for r in (lm["rows"] if lm else [])
                                   if not r["note"].startswith("not usable")},
    }


def load(subject):
    """{subject, reference, entries} or None when this person has no history yet. A damaged file
    raises (json error) instead of being treated as empty, so it is never silently overwritten."""
    f = history_path(subject)
    return json.loads(f.read_text()) if f.exists() else None


def add_entry(subject, analysis, when=None):
    """Add one comparison to the person's history and save it. Returns the history."""
    history = open_history(subject, analysis["reference"]["file"], when)
    entry = entry_from(analysis, when)
    same = lambda e: (e["second_scan"], e["when"]) == (entry["second_scan"], entry["when"])
    history["entries"] = sorted([e for e in history["entries"] if not same(e)] + [entry], key=lambda e: e["when"])
    f = history_path(subject)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(history, indent=2))
    os.replace(tmp, f)              # the old file stays whole if the program dies while writing
    return history


def table(history):
    """One printable line per entry."""
    lines = []
    for e in history["entries"]:
        flag = "  DIFFERENT PERSON?" if e.get("identity_match") is False else ""
        if e["outward"] is None:
            lines.append(f"{e['when']}  {e['verdict']:4s}  could not be compared  ({e['second_scan']}){flag}")
            continue
        parts = [f"{label} {e[label]['mm']:.1f} mm {e[label]['where']}" + ("" if e[label]["above_floor"] else " (noise)")
                 for label in ("outward", "inward")]
        lines.append(f"{e['when']}  {e['verdict']:4s}  " + " | ".join(parts) + f"  ({e['second_scan']}){flag}")
    return lines


def save_trend(history, png):
    """Left: the largest outward (up) and inward (down) change of every entry, with the noise floor
    as a gray band; a point inside the band cannot be told from noise. Right: how each landmark
    distance differs from the first scan."""
    entries = history["entries"]
    x = np.arange(len(entries))
    nan = float("nan")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.8))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.2, wspace=0.22)
    floor = np.array([e["noise_floor_mm"] if e["noise_floor_mm"] is not None else nan for e in entries])
    if len(x):
        ax.fill_between(x, -floor, floor, color="0.85", label="noise floor (cannot be told from noise)")
    for label, sign, col in (("outward", 1.0, "#b2182b"), ("inward", -1.0, "#2166ac")):
        ax.plot(x, [sign * e[label]["mm"] if e[label] else nan for e in entries], "o-", color=col,
                label=f"largest {label} change")
    failed = [i for i, e in enumerate(entries) if e["outward"] is None]
    if failed:
        ax.plot(failed, [0.0] * len(failed), "kx", markersize=10, label="could not be compared")
    ax.axhline(0.0, color="0.4", lw=0.8)
    ax.set_ylabel("mm (up = outward, down = inward)")
    ax.legend(fontsize=8.5, loc="upper left")
    for name in sorted({n for e in entries for n in e["landmark_difference_mm"]}):
        ax2.plot(x, [e["landmark_difference_mm"].get(name, nan) for e in entries], "o-", label=name)
    ax2.axhline(0.0, color="0.4", lw=0.8)
    ax2.set_ylabel("landmark distance: difference from the first scan (mm)")
    if ax2.lines[:-1]:
        ax2.legend(fontsize=8.5, loc="best")
    for a in (ax, ax2):
        a.set_xticks(x, [e["when"] for e in entries], rotation=30, ha="right")
    simulated = any(e["simulated"] for e in entries)
    P.figure_header(fig, f"History of '{history['subject']}'" + (" - SIMULATED scans, no real change" if simulated else ""),
                    f"Every point is one later scan compared against the first scan ({history['reference']}).")
    P.figure_footer(fig, "Landmark distances jitter by 1-3 mm from scan to scan; identity of the person is not checked.")
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png


def demo_history(mesh_arg=None):
    """A simulated series: the same head with a swelling on the subject's right cheek that grows
    0, 1, 2, 3 mm over four 'visits' 30 days apart. Nothing is saved to data/history: it only shows
    what a history looks like. The first visit has no change, so it shows what noise alone gives."""
    # imported here because report imports this module (for --subject): a top-level import would be circular
    from src.ai.report import compare_scans, demo_later_scan
    from src.viewer.runs import load_target, out_dir_for, scale_of
    ref, ref_path = load_target(mesh_arg)
    summary = out_dir_for(ref_path) / "summary.json"
    saved = json.loads(summary.read_text()) if summary.exists() else {}
    lm = saved.get("landmarks", {})
    history = {"subject": "demo", "reference": ref_path.name, "entries": []}
    for i, bump in enumerate(config.HISTORY["demo_bumps_mm"]):
        later = demo_later_scan(ref, bump_mm=bump, dent_mm=0.0, seed=config.SYNTHETIC["random_seed"] + i)
        a = compare_scans(ref, later, ref_file=ref_path.name, later_file=f"simulated visit {i + 1} (+{bump:g} mm)",
                          scale=scale_of(ref_path), simulated=True,
                          noise_floor_mm=saved.get("validation", {}).get("noise_floor_mm"),
                          landmark_jitter=lm.get("noise_floor_mm"), landmark_usable=lm.get("usable"))
        when = datetime(2026, 1, 1) + timedelta(days=config.HISTORY["demo_days_between"] * i)
        history["entries"].append(entry_from(a, when.date().isoformat()))
    return history, out_dir_for(ref_path) / "m7_history.png"


def main():
    ap = argparse.ArgumentParser(description="Show the history of one person's comparisons.")
    ap.add_argument("subject", nargs="?", help="name used with src.ai.report --subject")
    ap.add_argument("--demo", action="store_true", help="simulated series instead of a saved history")
    ap.add_argument("--mesh", help="mesh for --demo (default: config.DEFAULT_MESH)")
    args = ap.parse_args()
    if args.demo:
        history, png = demo_history(args.mesh)
    elif args.subject:
        history = load(args.subject)
        if history is None:
            raise SystemExit(f"no history for {args.subject!r} in {config.HISTORY['dir']}")
        png = config.RESULTS_DIR / f"history_{args.subject}.png"
    else:
        ap.error("give a subject name or --demo")
    print(f"{history['subject']}: {len(history['entries'])} entries against {history['reference']}")
    print("\n".join(table(history)))
    print("saved", save_trend(history, png))


if __name__ == "__main__":
    main()
