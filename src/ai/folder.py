"""Folder mode: all scans of one person in one folder, compared in one go and added to the person's history.

    face3d\\Scripts\\python.exe -m src.ai.folder data\\visits\\anna --subject anna
    face3d\\Scripts\\python.exe -m src.ai.folder data\\visits\\anna --subject anna --no-llm

Nothing new is measured here: this only chains the tools that already exist, in the order a person would.
  1. The date of each scan comes from its file name (YYYY-MM-DD anywhere in it, e.g. anna_2026-01-15.ply).
     A file without one gets the date the file was last changed, and the output says so: that date may be
     the day it was copied, not the day it was scanned.
  2. The EARLIEST scan is the first scan (the baseline). Every entry of a history is measured against the same
     first scan (src/ai/history.py), so a person whose history already uses another first scan is refused
     before any work is done.
  3. If the first scan has no noise floor yet, it is measured (src.viewer.validation_figure, about 20 s,
     simulated noise): without one no change can be called above or within the noise.
  4. Every later scan is compared with the first (src.ai.report): its own PDF, and one entry in the history.
  5. The history table and trend figure are made, as `python -m src.ai.history <subject>` would.

Only .ply, .obj and .stl files are read; other files (a simulated scan's .sim.json, notes) are skipped.
The scans must be prepared meshes in millimetres, like every other input of this project.
"""
import argparse
import json
import re
from datetime import date
from pathlib import Path

import config
from src.ai import history
from src.ai.history_store import HistoryError, check_subject
from src.viewer import timelapse

DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
MESH_SUFFIXES = (".ply", ".obj", ".stl")


def plan(folder):
    """[(path, YYYY-MM-DD, date_from_name)] for the scans in `folder`, earliest first (ties by file name).
    Refuses a folder with fewer than two scans and a date in a name that is not a real day."""
    folder = Path(folder)
    if not folder.is_dir():
        raise HistoryError(f"{folder}: not a folder")
    scans = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in MESH_SUFFIXES:
            continue
        m = DATE.search(p.stem)
        when = history.scan_date(m.group(0)) if m else date.fromtimestamp(p.stat().st_mtime).isoformat()
        scans.append((p, when, bool(m)))
    if len(scans) < 2:
        raise HistoryError(f"{folder}: a history needs at least two scans (.ply, .obj or .stl), found {len(scans)}")
    return sorted(scans, key=lambda s: (s[1], s[0].name))


def _has_floor(first):
    from src.viewer.runs import out_dir_for          # loads Open3D: only when there is work to do
    summary = out_dir_for(first) / "summary.json"
    return summary.exists() and json.loads(summary.read_text()).get("validation", {}).get("noise_floor_mm") is not None


def run(folder, subject, use_llm=None, measure_floor=True, log=print, consent_date=None):
    """Compare every scan of `folder` with the earliest one and add each to `subject`'s history (a new person
    needs `consent_date`, the day they agreed). Returns (history, trend figure path)."""
    from src.ai import report                         # heavy imports (Open3D, MediaPipe) only when it runs
    from src.viewer import validation_figure

    check_subject(subject)
    scans = plan(folder)
    (first, first_day, _), later = scans[0], scans[1:]
    history.open_history(subject, first.name, consent_date=consent_date)   # a refused person stops here, before any work
    log(f"{len(scans)} scans of {subject}. First scan (baseline): {first.name}, {first_day}")
    for p, when, from_name in scans:
        if not from_name:
            log(f"  {p.name}: no date in the file name, used the file's own date {when}")
    if measure_floor and not _has_floor(first):
        log("The first scan has no noise floor yet: measuring it (simulated scans, about 20 s)...")
        floor = validation_figure.run(str(first))["noise_floor_mm"]
        log(f"  noise floor {floor:.2f} mm")
    for i, (p, when, _) in enumerate(later, 1):
        log(f"[{i}/{len(later)}] {when}  {p.name}: comparing with the first scan...")
        analysis, pdf = report.run(str(first), str(p), use_llm=use_llm, subject=subject, when=when,
                                   consent_date=consent_date)
        ch = analysis["change"]
        log(f"  quality {analysis['quality']['verdict'].upper()}; " + (
            "the scans could not be lined up" if ch is None else
            f"largest outward {ch['outward']['mm']:.1f} mm {ch['outward']['where']}, "
            f"largest inward {ch['inward']['mm']:.1f} mm {ch['inward']['where']}") + f"; PDF {pdf}")
    h = history.load(subject)
    png = history.save_trend(h, config.RESULTS_DIR / f"history_{subject}.png")
    trend = history.trend_paragraph(h, use_llm=bool(use_llm))
    log("")
    log(f"{subject}: {len(h['entries'])} entries against {h['reference']}")
    log("\n".join(history.table(h)))
    log(f"saved {png}")
    try:
        log(f"saved {timelapse.run(subject)[0]} (the time-lapse of the visits)")
    except HistoryError as e:                       # no comparison could be lined up: nothing to animate
        log(f"time-lapse: not made, {e}")
    log(f"\n{trend['text']}\n(source: {trend['source']}." + (f" {trend['note']})" if trend["note"] else ")"))
    return h, png


def main():
    ap = argparse.ArgumentParser(description="Compare every scan in a folder with the earliest one and build the "
                                             "person's history.")
    ap.add_argument("folder", help="folder with the scans of one person (dates in the file names: name_YYYY-MM-DD.ply)")
    ap.add_argument("--subject", required=True, help="the person's name in the history (letters, digits, - and _)")
    ap.add_argument("--no-llm", action="store_true", help="template text only, contact no language model")
    ap.add_argument("--no-floor", action="store_true", help="do not measure a missing noise floor first")
    ap.add_argument("--consent", action="store_true", help="the person agreed to be stored (needed for a new person; "
                                                           "recorded with today's date)")
    args = ap.parse_args()
    try:
        run(args.folder, args.subject, use_llm=False if args.no_llm else None, measure_floor=not args.no_floor,
            consent_date=date.today().isoformat() if args.consent else None)
    except HistoryError as e:
        raise SystemExit(f"nothing was done: {e}")


if __name__ == "__main__":
    main()
