"""History tracker (milestone 7, stretch): keep the result of every comparison of one person and
show how the change developed over time.

    face3d\\Scripts\\python.exe -m src.ai.report first_mm.ply later_mm.ply --subject anna --date 2026-11-16 --consent
    face3d\\Scripts\\python.exe -m src.ai.history anna          # table + results/history_anna.png + trend sentence
    face3d\\Scripts\\python.exe -m src.ai.history anna --llm    # the local LLM may rewrite the trend sentence
    face3d\\Scripts\\python.exe -m src.ai.history --demo        # simulated series on head_mm.ply (~1 min)
    face3d\\Scripts\\python.exe -m src.ai.history anna --export anna.csv    # everything stored about anna, for anna
    face3d\\Scripts\\python.exe -m src.ai.history anna --delete             # asks for the name again, then deletes

--consent is needed the first time a person is stored: it records that they agreed, with today's date.

Storage: an SQLite database, data/history/history.db (src/ai/history_store.py). It started as one JSON file
per person; a database keeps every person in one file that any SQLite tool can search, makes each save one
transaction (a crash never leaves half a record), and lets the key (person, later scan, date) enforce the
replace rule below. The folder is inside data/, which git ignores: the records hold face measurements of a
person and must never be committed.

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
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.ai import history_store as store
from src.ai.history_store import HistoryError, load      # noqa: F401  (report.py and the tests use history.HistoryError / history.load)
from src.viewer import plotting as P


def scan_date(when=None):
    """`when` as YYYY-MM-DD (default: today)."""
    try:
        return date.fromisoformat(when).isoformat() if when else date.today().isoformat()
    except (TypeError, ValueError):
        raise HistoryError(f"date {when!r}: write it as YYYY-MM-DD") from None


def open_history(subject, reference, when=None, consent_date=None):
    """The person's history (a new, empty one if there is none), after every check that can refuse an
    entry. report.run calls it BEFORE the comparison, so a typing mistake stops at once and not after
    the PDF has been written. A NEW person is refused without `consent_date` (the day they agreed)."""
    scan_date(when)
    history = load(subject)
    if history is None:
        if not consent_date:
            raise HistoryError(f"{subject!r} has no history yet: a new person is only stored after they agreed "
                               "(record their consent: --consent, or answer yes in the window)")
        scan_date(consent_date)
        history = {"subject": subject, "reference": reference, "entries": []}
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
        # volume above the noise floor per region (report.measure_change); [] for reports made before regions existed
        "regions": [{k: r[k] for k in ("region", "outward_ml", "inward_ml")} for r in (change or {}).get("regions") or []],
        # a distance the report marked "not usable on this mesh" (jitter too large, e.g. nose-to-chin
        # under a beard) is left out: tens of mm of jitter would be read as a trend
        "landmark_difference_mm": {r["name"]: r["difference_mm"] for r in (lm["rows"] if lm else [])
                                   if not r["note"].startswith("not usable")},
    }


def add_entry(subject, analysis, when=None, consent_date=None):
    """Add one comparison to the person's history and save it. Returns the history.
    `consent_date` (YYYY-MM-DD) is required for a new person and ignored for one who is already stored."""
    history = open_history(subject, analysis["reference"]["file"], when, consent_date)
    entry = entry_from(analysis, when)
    store.save_entry(subject, history["reference"], entry, consent_date)
    # none when the scans could not be lined up; then a field kept from an earlier run of this entry must go too,
    # or the time-lapse would show a change map for a comparison that failed
    store.save_field(subject, entry, analysis.get("field"))
    return load(subject)


def table(history):
    """One printable line per entry."""
    lines = []
    for e in history["entries"]:
        flag = "  DIFFERENT PERSON?" if e.get("identity_match") is False else ""
        if e["outward"] is None:
            lines.append(f"{e['when']}  {e['verdict']:4s}  could not be compared  ({e['second_scan']}){flag}")
            continue
        def judged(label):                       # without a noise floor a change is not "noise", it is unjudged
            if e[label]["above_floor"]:
                return ""
            return " (no noise floor measured)" if e["noise_floor_mm"] is None else " (noise)"

        parts = [f"{label} {e[label]['mm']:.1f} mm {e[label]['where']}" + judged(label) for label in ("outward", "inward")]
        vols = [r for r in e.get("regions") or []                           # old entries and no floor: none
                if r["outward_ml"] is not None and r["outward_ml"] + r["inward_ml"] > 0]
        if vols:
            top = max(vols, key=lambda r: r["outward_ml"] + r["inward_ml"])
            parts.append(f"most volume: {top['region']} {top['outward_ml'] + top['inward_ml']:.2f} ml")
        lines.append(f"{e['when']}  {e['verdict']:4s}  " + " | ".join(parts) + f"  ({e['second_scan']}){flag}")
    return lines


def save_trend(history, png):
    """Left: the largest outward (up) and inward (down) change of every entry, with the noise floor
    as a gray band; a point inside the band cannot be told from noise. Middle: the volume above the
    noise floor per region (outward + inward). Right: how each landmark distance differs from the first scan."""
    entries = history["entries"]
    x = np.arange(len(entries))
    nan = float("nan")
    fig, (ax, ax3, ax2) = plt.subplots(1, 3, figsize=(18, 5.8))
    fig.subplots_adjust(left=0.05, right=0.99, top=0.8, bottom=0.2, wspace=0.25)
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
    # volume per region: None (no floor) and entries made before regions existed are gaps, not zero
    def volume(e, region):
        r = next((r for r in e.get("regions") or [] if r["region"] == region), None)
        return nan if r is None or r["outward_ml"] is None else r["outward_ml"] + r["inward_ml"]
    zero = []                                        # 0 ml in every scan: named in one line, not drawn on top of each other
    for region in sorted({r["region"] for e in entries for r in e.get("regions") or []}):
        ys = np.array([volume(e, region) for e in entries])
        if np.all(np.isnan(ys)):                     # no floor in any entry: nothing to draw for this region
            continue
        if np.nanmax(ys) > 0:
            ax3.plot(x, ys, "o-", label=region)
        else:
            zero.append(region)
    ax3.set_ylabel("volume above the noise floor, out + in (ml)")
    if ax3.lines:
        ax3.legend(fontsize=8.5, loc="upper left")
    if zero:
        ax3.set_title("0 ml in every scan: " + ", ".join(zero), fontsize=8.5, color="0.4", wrap=True)
    elif not ax3.lines:
        ax3.text(0.5, 0.5, "no volumes: no noise floor measured", ha="center", va="center",
                 transform=ax3.transAxes, color="0.4")
    for name in sorted({n for e in entries for n in e["landmark_difference_mm"]}):
        ax2.plot(x, [e["landmark_difference_mm"].get(name, nan) for e in entries], "o-", label=name)
    ax2.axhline(0.0, color="0.4", lw=0.8)
    ax2.set_ylabel("landmark distance: difference from the first scan (mm)")
    if ax2.lines[:-1]:
        ax2.legend(fontsize=8.5, loc="best")
    for a in (ax, ax3, ax2):
        a.set_xticks(x, [e["when"] for e in entries], rotation=30, ha="right")
    simulated = any(e["simulated"] for e in entries)
    P.figure_header(fig, f"History of '{history['subject']}'" + (" - SIMULATED scans, no real change" if simulated else ""),
                    f"Every point is one later scan compared against the first scan ({history['reference']}).")
    P.figure_footer(fig, "Landmark distances jitter by 1-3 mm from scan to scan; who the person is: see the identity check in the report.")
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png


def trend_paragraph(history, use_llm=None, generate=None):
    """{text, source, note}: a short description of how the change developed over the scans.

    Same two layers as the report: a fixed sentence built from the stored numbers always works; the
    local language model may rewrite it, and its text is kept only if every number in it is one of the
    numbers it was given (report.llm_paragraph). The model gets the numbers WITHOUT dates and scan
    numbers: every extra number in the facts is one more number the check would let through.

    Limits: the check sees numbers, not claims. In the first real run the model wrote that a 0.4 mm
    change was "above the noise floor of 0.6 mm" and named a place for a scan it had no place for;
    every number was right, so the text passed. That is why the model is OFF by default here (--llm
    turns it on) and why its text must be read against the table. The largest change of each
    scan may sit at a different place; only the place of the latest scan is named. With fewer than two
    compared scans there is no series and the model is not asked."""
    from src.ai.report import llm_paragraph, verdicts_of       # imported here: report imports this module
    entries = history["entries"]
    done = [e for e in entries if e["outward"] is not None]
    failed = len(entries) - len(done)
    gap = f" {failed} scan(s) could not be compared and are left out." if failed else ""
    if len(done) < 2:
        text = ("No scan of this history could be compared." if not done else
                "Only one later scan could be compared, so there is no series to describe yet.")
        return {"text": text + gap, "source": "template", "note": None}

    first, last = done[0], done[-1]
    floor = last["noise_floor_mm"]
    above = sum(e["outward"]["above_floor"] or e["inward"]["above_floor"] for e in done)

    def judged(e, label):
        if e["noise_floor_mm"] is None:
            return "noise floor unknown"
        return ("above" if e[label]["above_floor"] else "within") + " the noise floor"

    template = (f"Over {len(done)} later scans ({first['when']} to {last['when']}) the largest outward change "
                f"went from {first['outward']['mm']:.1f} mm to {last['outward']['mm']:.1f} mm "
                f"({last['outward']['where']}, {judged(last, 'outward')}) and the largest inward change from "
                f"{first['inward']['mm']:.1f} mm to {last['inward']['mm']:.1f} mm ({last['inward']['where']}, "
                f"{judged(last, 'inward')}). {above} of {len(done)} scans showed a change above the noise floor."
                + gap)
    fact_lines = [f"later scans compared: {len(done)}"]
    for label in ("outward", "inward"):
        # every value carries its own verdict: given the bare numbers, the model called all of them
        # "above the noise floor", and the number check cannot catch that
        series = ", ".join(f"{e[label]['mm']:.1f} mm ({judged(e, label)})" for e in done)
        fact_lines.append(f"largest {label} change of each scan, oldest first: {series}")
        fact_lines.append(f"place of the latest {label} change only: {last[label]['where']}")
    fact_lines.append("noise floor: not measured" if floor is None else f"noise floor: {floor:.1f} mm")
    fact_lines.append(f"scans with a change above the noise floor: {above} of {len(done)}")
    verdicts = verdicts_of((e[label]["mm"], None if e["noise_floor_mm"] is None else e[label]["above_floor"])
                           for e in done for label in ("outward", "inward"))
    return llm_paragraph(template, fact_lines, "describes how a face changed over several 3D scans", use_llm,
                         generate, verdicts)


def demo_history(mesh_arg=None):
    """A simulated series: the same head with a swelling on the subject's right cheek that grows
    0, 1, 2, 3 mm over four 'visits' 30 days apart. Nothing is saved to data/history: it only shows
    what a history looks like. The first visit has no change, so it shows what noise alone gives.
    Returns (history, trend png, (first-scan points, [(entry, change field)])), the last for the time-lapse."""
    # imported here because report imports this module (for --subject): a top-level import would be circular
    from src.ai.report import compare_scans, demo_later_scan
    from src.viewer.runs import load_target, out_dir_for, scale_of
    ref, ref_path = load_target(mesh_arg)
    summary = out_dir_for(ref_path) / "summary.json"
    saved = json.loads(summary.read_text()) if summary.exists() else {}
    lm = saved.get("landmarks", {})
    history = {"subject": "demo", "reference": ref_path.name, "entries": []}
    frames = []
    for i, bump in enumerate(config.HISTORY["demo_bumps_mm"]):
        later = demo_later_scan(ref, bump_mm=bump, dent_mm=0.0, seed=config.SYNTHETIC["random_seed"] + i)
        a = compare_scans(ref, later, ref_file=ref_path.name, later_file=f"simulated visit {i + 1} (+{bump:g} mm)",
                          scale=scale_of(ref_path), simulated=True,
                          noise_floor_mm=saved.get("validation", {}).get("noise_floor_mm"),
                          landmark_jitter=lm.get("noise_floor_mm"), landmark_usable=lm.get("usable"))
        when = datetime(2026, 1, 1) + timedelta(days=config.HISTORY["demo_days_between"] * i)
        history["entries"].append(entry_from(a, when.date().isoformat()))
        if a["field"] is not None:
            frames.append((history["entries"][-1], a["field"]["values"]))
    points = np.asarray(ref.vertices, dtype=np.float32)
    return history, out_dir_for(ref_path) / "m7_history.png", (points, frames)


def main():
    ap = argparse.ArgumentParser(description="Show the history of one person's comparisons.")
    ap.add_argument("subject", nargs="?", help="name used with src.ai.report --subject")
    ap.add_argument("--demo", action="store_true", help="simulated series instead of a saved history")
    ap.add_argument("--mesh", help="mesh for --demo (default: config.DEFAULT_MESH)")
    ap.add_argument("--llm", action="store_true", help="let the local LLM rewrite the trend sentence (its numbers "
                                                       "are checked, its claims cannot be: read it against the table)")
    ap.add_argument("--export", metavar="FILE.csv", help="write everything stored about this person to a CSV file")
    ap.add_argument("--delete", action="store_true", help="delete this person's history (asks for the name again)")
    ap.add_argument("--yes", action="store_true", help="with --delete: do not ask")
    args = ap.parse_args()
    if args.subject and (args.export or args.delete):
        try:
            if args.export:
                print(f"wrote {store.export_csv(args.subject, args.export)} rows to {args.export}")
            if args.delete:
                if load(args.subject) is None:
                    raise SystemExit(f"no history for {args.subject!r}: nothing deleted")
                if not args.yes and input(f"Type {args.subject} to delete their whole history: ").strip() != args.subject:
                    raise SystemExit("not deleted")
                print("deleted:", "; ".join(store.delete_person(args.subject)))
                print("PDF reports in reports/ are named after scan files, not people: remove those by hand.")
        except HistoryError as e:
            raise SystemExit(str(e)) from None
        return
    if args.demo:
        history, png, (points, frames) = demo_history(args.mesh)
    elif args.subject:
        try:
            history = load(args.subject)
        except HistoryError as e:                # a bad name: a message, not a traceback
            raise SystemExit(str(e)) from None
        if history is None:
            raise SystemExit(f"no history for {args.subject!r} in {config.HISTORY['dir']}")
        png = config.RESULTS_DIR / f"history_{args.subject}.png"
    else:
        ap.error("give a subject name or --demo")
    print(f"{history['subject']}: {len(history['entries'])} entries against {history['reference']}")
    if not args.demo:
        print(f"consent recorded: {store.consent_date(args.subject) or 'not recorded (stored before consent was asked)'}")
    print("\n".join(table(history)))
    print("saved", save_trend(history, png))
    from src.viewer import timelapse                   # here: timelapse is only needed when a history is shown
    try:
        if args.demo:
            gif, _ = timelapse.render(points, frames, "simulated demo", png.with_name("m7_timelapse.gif"),
                                      png.with_name("m7_timelapse.png"))
        else:
            gif, _ = timelapse.run(args.subject)
        n = len(frames) if args.demo else len(store.load_fields(args.subject)[1])
        print(f"time-lapse: {gif} ({n} of {len(history['entries'])} entries have a saved change field)")
    except HistoryError as e:                          # entries from before the time-lapse: a note, not a failure
        print(f"time-lapse: not made, {e}")
    trend = trend_paragraph(history, use_llm=args.llm)      # after the figure: the LLM is slow
    print(f"\n{trend['text']}\n(source: {trend['source']}." + (f" {trend['note']})" if trend["note"] else ")"))


if __name__ == "__main__":
    main()
