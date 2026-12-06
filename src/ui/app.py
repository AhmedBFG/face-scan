"""Desktop UI for the face-change prototype (Tkinter + Pillow: both already installed).

    face3d\\Scripts\\python.exe -m src.ui.app        (or double-click launch_ui.bat / the Desktop shortcut)

The window does no measuring itself. Every button runs the same command-line tool you could type
(src.ai.report, src.ai.history, src.viewer.demo) as a SEPARATE process and shows what it wrote.
Why a separate process and not a function call:
  * Open3D's off-screen rendering and MediaPipe should not run on a worker thread of a Tk program.
  * The window stays responsive while a comparison runs (about a minute on this machine).
  * The CLI and the UI can never disagree: there is only one implementation of the measuring.
  * The local language model and the 3D viewer must not use the 4 GB GPU together, so while a job
    runs every button is disabled.

How it looks is in src/ui/widgets.py (sharp text on a scaled display, a result dashboard, an image that
fits its space). The result of a comparison is shown as a dashboard: verdict banner, three numbers, what
the interpretation says, the quality checks as a table; "Full text" shows the same as plain text.

Non-clinical visualization prototype, never a medical measurement device (said again in the window).
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import config
from src.ai import history_store
from src.ai.numbers import change_decimals, confidence_line, volume_line
from src.ui import widgets
from src.ui.widgets import C, Dashboard, ImageView

LIMITS = ("Non-clinical visualization prototype, not a medical device. A change is only meaningful when "
          "it is above the noise floor shown in the report. A simulated change shows the method, not a person.")
EMPTY = ("Pick a first scan and a second scan from the lists, then press \"Run comparison\".\n\n"
         "No second scan? Press \"Simulated demo\": a known bump and dent are added to the first scan.\n\n"
         "A scan that has not been checked before needs \"Measure noise floor\" once, so that a change can be "
         "judged against the noise.")
HEADLINE = {"pass": "Scans are fine to compare", "warn": "Compare with care", "fail": "Do not rely on this comparison"}


# ----------------------------------------------------------------------------
# Pure helpers (no window needed, tested in tests/test_ui.py)
# ----------------------------------------------------------------------------
def compare_args(first, second, use_llm, subject, date, consent=False, confidence=False):
    """Arguments after `python` for src.ai.report. A blank first scan means the default mesh and a blank
    second scan means a simulated change (the report's own behaviour). A date and consent only matter with
    a subject (consent: a new person agreed to be stored). confidence: also the how-sure map (a few seconds more)."""
    args = ["-m", "src.ai.report", first or str(config.DEFAULT_MESH)]
    if second:
        args.append(second)
    if not use_llm:
        args.append("--no-llm")
    if confidence:
        args.append("--confidence")
    if subject:
        args += ["--subject", subject]
        if date:
            args += ["--date", date]
        if consent:
            args.append("--consent")
    return args


def history_args(subject, demo, use_llm):
    """Arguments after `python` for src.ai.history: a saved person, or the simulated series."""
    return ["-m", "src.ai.history"] + (["--demo"] if demo else [subject]) + (["--llm"] if use_llm else [])


def folder_args(folder, subject, use_llm, consent=False):
    """Arguments after `python` for src.ai.folder: every scan of one person's folder against the earliest one."""
    return (["-m", "src.ai.folder", folder, "--subject", subject] + ([] if use_llm else ["--no-llm"])
            + (["--consent"] if consent else []))


CONSENT_QUESTION = ("{name} has no history yet.\n\nHas {name} agreed that their face measurements are stored on this "
                    "computer? Their consent is recorded with today's date. Their history can be exported or deleted "
                    "at any time on the History tab.")


def validation_args(first, noise_mm=None, noise_kind=None):
    """Arguments after `python` for src.viewer.validation_figure: the simulated bumps and no-change scans
    that measure the noise floor of the first scan's mesh (it fills the 'validation' part of summary.json).
    A scan session passes the noise its scans were made with, so the floor matches them."""
    args = ["-m", "src.viewer.validation_figure", first or str(config.DEFAULT_MESH)]
    if noise_mm is not None:
        args += ["--noise-mm", str(noise_mm)]
    if noise_kind:
        args += ["--noise-kind", noise_kind]
    return args


def floor_kind_after(section):
    """'smooth' when this comparison's noise-kind check warned (smooth noise, but a floor measured with independent
    noise): the noise floor should then be measured again with smooth noise. None otherwise."""
    warned = any(c["name"] == "noise kind" and c["verdict"] == "warn" for c in section["quality"]["checks"])
    return "smooth" if warned else None


def session_args(source, preset):
    """Arguments after `python` for src.synthetic.scan_session: two simulated scan files from `source`
    (blank = the default head) as the chosen scanner."""
    return ["-m", "src.synthetic.scan_session"] + ([source] if source else []) + ["--preset", preset]


ASK_HINT = ("Ask about this result, e.g. \"Where did it change most?\" or \"Is it above the noise?\". Answered from "
            "this report's numbers only; a typed question never leaves this computer.")


def ask_args(summary, question, use_llm):
    """Arguments after `python` for src.ai.ask. With use_llm it may use the LOCAL model, never an online one."""
    return ["-m", "src.ai.ask", str(summary), question] + (["--llm"] if use_llm else [])


def parse_answer(stdout):
    """The {text, source, note} that src.ai.ask printed on its 'ANSWER {...}' line, or None."""
    for line in reversed(stdout.splitlines()):
        if line.startswith("ANSWER "):
            return json.loads(line[len("ANSWER "):])
    return None


def parse_session(stdout):
    """The session dict that scan_session printed on its 'SESSION {...}' line, or None if there is none."""
    for line in reversed(stdout.splitlines()):
        if line.startswith("SESSION "):
            return json.loads(line[len("SESSION "):])
    return None


def project_path(path):
    """`path` relative to the project when it is inside it (what the lists show), else unchanged."""
    try:
        return str(Path(path).relative_to(config.ROOT))
    except ValueError:
        return str(path)


def session_scans_text(truth):
    """What the first step of a session reports, like a scanner's end-of-scan summary. The hidden change
    is NOT named here: it is revealed together with the result."""
    p = truth["points"]
    lines = ["Step 1 of 3 done: two scans were captured by a simulated " + truth["preset"] + ".", "",
             f"  Scan A (first visit):  {p[0]:,} points, {truth['triangles'][0]:,} triangles",
             f"  Scan B (follow-up):    {p[1]:,} points, {truth['triangles'][1]:,} triangles",
             f"  Each scan has its own points, its own random head pose and {truth['noise_mm']:g} mm of "
             f"{truth['noise_kind']} noise."]
    if truth["hole_radius_mm"]:
        lines.append(f"  Each scan has a hole of {truth['hole_radius_mm']:g} mm radius at the chin.")
    lines += ["  A change was hidden in scan B. After the result, \"Reveal the hidden truth\" shows it next to "
              "what the tool found.", ""]
    return "\n".join(lines)


def mesh_choices(dirs=None):
    """The prepared meshes to offer in the lists: every .ply in data/ and in the prepared HUTUBS folder,
    as paths relative to the project (what the command line takes)."""
    out = []
    for d in dirs or (config.DATA_DIR, config.HUTUBS_DIR):
        for p in sorted(Path(d).glob("*.ply")) if Path(d).exists() else []:
            out.append(project_path(p))
    return out


def format_floor(validation):
    """The 'validation' part of summary.json as readable text: the noise floor and what it means."""
    s = validation["settings"]
    always = validation["smallest_height_always_found_mm"]
    lines = [f"Noise floor: {validation['noise_floor_mm']:.2f} mm", "",
             f"It is the largest false change this method showed in {validation['noise_repeats']} simulated scans "
             f"where nothing had changed. The noise was SIMULATED ({s['sensor_noise_mm']:g} mm per point, "
             f"{s.get('noise_kind', 'independent')}): no real scanner was measured, so a real scan's floor is likely higher.",
             "", "Bumps found among the simulated ones:"]
    lines += [f"  {h} mm: {v['detected']} of {v['n']}" for h, v in validation["per_height"].items()]
    lines += ["", "The smallest height always found: " + (f"{always:g} mm" if always is not None else "none of the heights"),
              "", "Run the comparison again: it will now say whether a change is above this noise floor."]
    return "\n".join(lines)


def summary_file(first):
    """results/<first scan name>/summary.json, where src.ai.report leaves its numbers."""
    return config.RESULTS_DIR / Path(first or config.DEFAULT_MESH).stem / "summary.json"


def judged(change, label):
    """('above' | 'within' | 'unknown', badge text) for the largest outward/inward change of a report."""
    if change[label]["above_floor"]:
        return "above", "ABOVE the noise floor"
    if change["noise_floor_mm"] is None:      # no floor: neither "within the noise" nor above it
        return "unknown", "No noise floor to judge it"
    return "within", "Within the noise floor"


def format_report(section):
    """The 'report' part of summary.json as readable text: quality, largest changes, interpretation."""
    q = section["quality"]
    lines = [f"Scan quality: {q['verdict'].upper()}"]
    lines += [f"  {c['verdict']:4s} {c['scan']}: {c['name']} - {c['reason']}" for c in q["checks"]]
    ch = section["change"]
    if ch is None:
        lines += ["", "The scans could not be lined up, so no change is shown."]
    else:
        lines += ["", f"Noise floor: {ch['noise_floor_mm']} mm" if ch["noise_floor_mm"] is not None
                  else "Noise floor: not measured yet (press 'Measure noise floor')"]
        d = change_decimals(ch)
        for label in ("outward", "inward"):
            c = ch[label]
            kind, _ = judged(ch, label)
            note = {"above": "", "unknown": "  (no noise floor to judge it)", "within": "  (within the noise)"}[kind]
            lines.append(f"Largest {label} change: {c['mm']:.{d}f} mm {c['where']}{note}")
        if volume_line(ch.get("regions")):
            lines.append(volume_line(ch.get("regions")))
        if confidence_line(ch):
            lines.append(confidence_line(ch))
    lines += ["", section["interpretation"], f"(source: {section['interpretation_source']})"]
    if section.get("interpretation_note"):
        lines.append(section["interpretation_note"])
    if truth_line(section):
        lines += ["", truth_line(section)]
    elif section["simulated"]:
        lines += ["", "The second scan is SIMULATED (the PDF's Limits say how)."]
    return "\n".join(lines)


def truth_line(section):
    """For a simulated scan session: the scanner, the hidden change and what the tool found, in one
    paragraph (None for every other report). Only a simulation can say this: a real scan has no known truth."""
    s, ch = section.get("session"), section["change"]
    if not s:
        return None
    hole = f", hole of {s['hole_radius_mm']:g} mm radius at the chin" if s["hole_radius_mm"] else ""
    text = (f"SIMULATED SESSION ({s['preset']}: {s['noise_mm']:g} mm {s['noise_kind']} noise{hole}). Hidden truth: "
            f"{s['bump_mm']:+g} mm at the right cheek and {s['dent_mm']:+g} mm at the left cheek.")
    if ch is None:
        return text + " The scans could not be lined up, so nothing was found."
    d = change_decimals(ch)
    return text + (f" The tool found {ch['outward']['mm']:.{d}f} mm outward ({ch['outward']['where']}) and "
                   f"{ch['inward']['mm']:.{d}f} mm inward ({ch['inward']['where']}).")


def dashboard(section):
    """The 'report' part of summary.json as what the dashboard shows: a verdict banner, up to three number
    cards (none when the scans could not be lined up), the interpretation and the checks as table rows."""
    q, ch = section["quality"], section["change"]
    verdict = q["verdict"]
    worst = next((c for c in q["checks"] if c["verdict"] == verdict), None)
    reason = ("All quality checks passed." if verdict == "pass" or worst is None
              else f"{worst['scan']}, {worst['name']}: {worst['reason']}")
    cards = []
    if ch is not None:
        floor = ch["noise_floor_mm"]
        cards.append({"title": "Noise floor", "kind": "plain" if floor is not None else "unknown", "badge": "",
                      "value": "not measured" if floor is None else f"{floor:.2f} mm",
                      "note": "Press \"Measure noise floor\"" if floor is None
                      else "the largest false change when nothing changed (simulated)"})
        for label in ("outward", "inward"):
            kind, badge = judged(ch, label)
            where = ch[label]["where"]
            cards.append({"title": f"Largest {label} change", "value": f"{ch[label]['mm']:.{change_decimals(ch)}f} mm",
                          "note": where[:1].upper() + where[1:], "badge": badge, "kind": kind})
    source = f"Source: {section['interpretation_source']}" + (f". {section['interpretation_note']}"
                                                              if section.get("interpretation_note") else "")
    return {"verdict": verdict, "headline": HEADLINE[verdict], "reason": reason, "cards": cards,
            "checks": [(c["scan"], c["name"], c["verdict"], c["reason"]) for c in q["checks"]],
            "says": section["interpretation"],
            "regions": "\n\n".join(x for x in (volume_line((ch or {}).get("regions")), confidence_line(ch)) if x),
            "source": source, "simulated": bool(section["simulated"]),
            "truth": truth_line(section)}


def tail(text, n=12):
    """The last n lines of a process's output: where its error message is."""
    return "\n".join(text.strip().splitlines()[-n:])


# ----------------------------------------------------------------------------
# The window
# ----------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        widgets.enable_dpi_awareness()      # before the first window exists, or the text is blurry
        super().__init__()
        px = widgets.setup_theme(self)
        self.title("Face change prototype (not a medical device)")
        widgets.dark_title_bar(self)
        w0, h0 = config.UI["window"]
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(px(w0), int(sw * 0.96)), min(px(h0), int(sh * 0.90))
        self.geometry(f"{w}x{h}+{(sw - w) // 2}+{max((sh - h) // 2 - px(20), 0)}")
        self.minsize(min(px(1000), w), min(px(640), h))
        try:
            from src.ui.icon import draw_icon
            self._icon = widgets.ImageTk.PhotoImage(draw_icon(64))
            self.iconphoto(True, self._icon)
        except Exception:                   # an icon is decoration: never stop the window for it
            pass
        self.results = queue.Queue()        # (callback, (code, stdout, stderr)) from the job thread
        self.busy_buttons = []              # disabled while a job runs
        self.pdf = None
        self._section = None                # the last successful report, for the "Full text" switch
        self._section_file = None           # the summary.json it came from (Ask reads it; _summary is reused by jobs)
        self._viewer = None                 # the 3D viewer process: the local LLM must not run next to it
        self._busy_since, self._tick_id = None, None
        self.first, self.second = tk.StringVar(), tk.StringVar()
        self.subject, self.date = tk.StringVar(), tk.StringVar()
        self.use_llm = tk.BooleanVar(value=config.REPORT["use_local_llm"])
        self.use_confidence, self.show_confidence = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.full_text = tk.BooleanVar(value=False)
        self.preset = tk.StringVar(value=config.SIM_SESSION["default"])
        self.hist_subject = tk.StringVar()
        self.hist_llm = tk.BooleanVar(value=config.UI["history_llm_default"])

        tabs = ttk.Notebook(self)
        self.compare_tab, self.history_tab = ttk.Frame(tabs), ttk.Frame(tabs)
        tabs.add(self.compare_tab, text="Compare two scans")
        tabs.add(self.history_tab, text="History of a person")
        self._build_compare(px)
        self._build_history(px)

        # The notice and the status line are packed FIRST, at the bottom: when the result is taller than the
        # window it is the tabs that get squeezed, never the "not a medical device" line.
        limits = ttk.Label(self, text=LIMITS, style="Muted.TLabel", wraplength=px(1100), width=1)
        limits.pack(side="bottom", fill="x", padx=px(10), pady=(0, px(10)))
        limits.bind("<Configure>", lambda e: limits.configure(wraplength=max(e.width - 4, 100)))
        bar = ttk.Frame(self)
        bar.pack(side="bottom", fill="x", padx=px(10), pady=px(6))
        self.status = ttk.Label(bar, text="Ready.")
        self.status.pack(side="left")
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=px(160))
        self.progress.pack(side="right")
        tabs.pack(fill="both", expand=True, padx=px(10), pady=(px(10), 0))
        self.after(150, self._poll)

    # -- building --------------------------------------------------------------
    def _button(self, parent, text, command, **grid):
        b = ttk.Button(parent, text=text, command=command)
        b.grid(**grid)
        self.busy_buttons.append(b)
        return b

    def _mesh_row(self, parent, row, label, var, px):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=px(3))
        box = ttk.Combobox(parent, textvariable=var, values=mesh_choices())
        box.configure(postcommand=lambda: box.configure(values=mesh_choices()))     # the list is read when opened
        box.grid(row=row, column=1, sticky="ew", padx=px(8))
        self._button(parent, "Browse...", lambda: self._browse(var), row=row, column=2)

    def _text_box(self, parent, mono=False, height=10):
        return tk.Text(parent, height=height, width=1, wrap="word", state="disabled", relief="flat", bg=C["card"],
                       fg=C["text"],
                       padx=12, pady=10, highlightthickness=1, highlightbackground=C["line"],
                       font="TkFixedFont" if mono else "TkTextFont")

    def _build_compare(self, px):
        f = self.compare_tab
        f.columnconfigure(0, weight=1, minsize=px(500))      # numbers and checks on the left ...
        f.columnconfigure(1, weight=2)                       # ... the heatmap and what it says on the right
        f.rowconfigure(2, weight=1)
        top = ttk.Frame(f)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=px(10), pady=(px(10), 0))
        top.columnconfigure(1, weight=1)
        self._mesh_row(top, 0, "First scan (reference)", self.first, px)
        self._mesh_row(top, 1, "Second scan (blank = simulated change)", self.second, px)
        who = ttk.Frame(top)
        who.grid(row=2, column=0, columnspan=3, sticky="w", pady=px(3))
        ttk.Label(who, text="Person (optional, adds to history)").pack(side="left")
        ttk.Entry(who, textvariable=self.subject, width=18).pack(side="left", padx=px(8))
        ttk.Label(who, text="Date of second scan YYYY-MM-DD (optional)").pack(side="left", padx=(px(16), 0))
        ttk.Entry(who, textvariable=self.date, width=13).pack(side="left", padx=px(8))
        # the kind of simulated noise "Measure noise floor" uses; set to smooth after a noise-kind warning
        # (on this line because the button row is full at the default window width)
        ttk.Label(who, text="Noise floor with").pack(side="left", padx=(px(16), 0))
        self.floor_kind = tk.StringVar(value=config.SYNTHETIC.get("noise_kind", "independent"))
        self.floor_kind_box = ttk.Combobox(who, textvariable=self.floor_kind, values=["independent", "smooth"],
                                           state="readonly", width=11)
        self.floor_kind_box.pack(side="left", padx=px(8))
        ttk.Label(who, text="noise").pack(side="left")
        ttk.Checkbutton(top, text="Let a language model write the PDF summary (Gemini, then the local Ollama; only "
                                  "numbers are sent, numbers are checked). Ask always uses the local model only.",
                        variable=self.use_llm).grid(row=3, column=0, columnspan=3, sticky="w", pady=px(3))
        sure = ttk.Frame(top)
        sure.grid(row=4, column=0, columnspan=3, sticky="w", pady=px(3))
        ttk.Checkbutton(sure, text=f"How sure: re-run the comparison {config.CONFIDENCE['runs']} times with fresh "
                                   "simulated noise (a few seconds more)", variable=self.use_confidence).pack(side="left")
        ttk.Checkbutton(sure, text="Show its map instead of the heatmap", variable=self.show_confidence,
                        command=self._show_image).pack(side="left", padx=(px(16), 0))

        row = ttk.Frame(f)
        row.grid(row=1, column=0, columnspan=2, sticky="ew", padx=px(10), pady=px(8))
        self.run_btn = ttk.Button(row, text="Run comparison", style="Primary.TButton", command=self.run_compare)
        self.demo_btn = ttk.Button(row, text="Simulated demo", command=self.run_demo)
        self.floor_btn = ttk.Button(row, text="Measure noise floor", command=self.run_floor)
        self.session_btn = ttk.Button(row, text="Simulated scan session", command=self.run_session)
        self.preset_box = ttk.Combobox(row, textvariable=self.preset, values=list(config.SIM_SESSION["presets"]),
                                       state="readonly", width=16)
        self.pdf_btn = ttk.Button(row, text="Open PDF report", command=self.open_pdf, state="disabled")
        self.viewer_btn = ttk.Button(row, text="Open 3D viewer", command=self.open_viewer)
        for b in (self.run_btn, self.demo_btn, self.floor_btn):
            b.pack(side="left", padx=(0, px(8)))
        self.session_btn.pack(side="left", padx=(px(16), px(4)))
        self.preset_box.pack(side="left")
        for b in (self.viewer_btn, self.pdf_btn):
            b.pack(side="right", padx=(px(8), 0))
        ttk.Checkbutton(row, text="Full text", variable=self.full_text, command=self._toggle_full).pack(
            side="right", padx=(px(8), px(16)))
        self.busy_buttons += [self.run_btn, self.demo_btn, self.floor_btn, self.session_btn, self.viewer_btn]

        res = ttk.Frame(f)
        res.grid(row=2, column=0, sticky="nsew", padx=(px(10), px(6)), pady=(0, px(10)))
        res.columnconfigure(0, weight=1)
        res.rowconfigure(0, weight=1)
        right = ttk.Frame(f)
        right.grid(row=2, column=1, sticky="nsew", padx=(px(6), px(10)), pady=(0, px(10)))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        self.compare_img = ImageView(right)
        self.compare_img.grid(row=0, column=0, sticky="nsew")
        self.compare_text = self._text_box(res)
        self.dashboard = Dashboard(res, right)              # its "What this says" box goes under the heatmap
        # "Ask the report" (src/ai/ask.py), inside the "What this says" box
        says = self.dashboard.says
        row = ttk.Frame(says)
        row.pack(fill="x", padx=px(10), pady=(px(2), px(4)))
        self.question = tk.StringVar()
        entry = ttk.Entry(row, textvariable=self.question)
        entry.pack(side="left", fill="x", expand=True)
        entry.bind("<Return>", lambda e: self.ask_report())
        self.ask_btn = ttk.Button(row, text="Ask", command=self.ask_report)
        self.ask_btn.pack(side="left", padx=(px(8), 0))
        self.busy_buttons.append(self.ask_btn)
        self.answer = ttk.Label(says, text=ASK_HINT, style="Muted.TLabel", justify="left", width=1)
        self.answer.pack(fill="x", padx=px(10), pady=(0, px(8)))
        says.bind("<Configure>", lambda e: self.answer.configure(wraplength=max(e.width - 28, 40)), add="+")
        self._asked_about = None
        self._show_message(EMPTY)

    def _build_history(self, px):
        f = self.history_tab
        f.columnconfigure(1, weight=1)
        f.rowconfigure(3, weight=1)
        ttk.Label(f, text="Person").grid(row=0, column=0, sticky="w", padx=px(10), pady=px(10))
        self.hist_box = ttk.Combobox(f, textvariable=self.hist_subject, width=28)
        self.hist_box.grid(row=0, column=1, sticky="w")
        self._button(f, "Refresh list", self.refresh_subjects, row=0, column=2, sticky="w", padx=px(8))
        ttk.Checkbutton(f, text="Let a language model rewrite the trend sentence, and in folder mode the reports' "
                                "interpretation (off by default: it once passed a false claim)",
                        variable=self.hist_llm).grid(row=1, column=0, columnspan=3, sticky="w", padx=px(10))
        row = ttk.Frame(f)
        row.grid(row=2, column=0, columnspan=3, sticky="w", padx=px(10), pady=px(8))
        show = ttk.Button(row, text="Show history", style="Primary.TButton", command=self.show_history)
        demo = ttk.Button(row, text="Simulated demo history", command=lambda: self.show_history(demo=True))
        self.folder_btn = ttk.Button(row, text="Add a folder of scans...", command=self.add_folder)
        export = ttk.Button(row, text="Export to CSV...", command=self.export_person)
        delete = ttk.Button(row, text="Delete this person...", command=self.delete_person)
        # made by "Show history" and folder mode; enabled only once there is one for what is shown
        self.timelapse_btn = ttk.Button(row, text="Play time-lapse", command=self.play_timelapse, state="disabled")
        self._timelapse = None
        show.pack(side="left", padx=(0, px(8)))
        demo.pack(side="left", padx=(0, px(8)))
        self.timelapse_btn.pack(side="left")
        self.folder_btn.pack(side="left", padx=(px(16), 0))
        export.pack(side="left", padx=(px(16), px(8)))
        delete.pack(side="left")
        self.busy_buttons += [show, demo, self.folder_btn, export, delete]
        body = ttk.Frame(f)
        body.grid(row=3, column=0, columnspan=3, sticky="nsew", padx=px(10), pady=(0, px(10)))
        body.columnconfigure(0, weight=1)
        body.rowconfigure(1, weight=1)
        self.history_text = self._text_box(body, mono=True, height=8)
        self.history_text.grid(row=0, column=0, sticky="ew", pady=(0, px(8)))
        self.history_img = ImageView(body)
        self.history_img.grid(row=1, column=0, sticky="nsew")
        self.refresh_subjects()

    # -- small actions ---------------------------------------------------------
    def _browse(self, var):
        path = filedialog.askopenfilename(initialdir=config.DATA_DIR,
                                          filetypes=[("Mesh", "*.ply *.obj *.stl"), ("All files", "*.*")])
        if path:
            var.set(path)

    def refresh_subjects(self):
        self.hist_box["values"] = history_store.subjects()

    @staticmethod
    def _show_text(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def _show_message(self, text):
        """Plain text in the result area (an empty-state hint, an error, the noise floor, the full text)."""
        self._show_text(self.compare_text, text)
        self.dashboard.grid_remove()
        self.dashboard.says.grid_remove()
        self.compare_text.grid(row=0, column=0, sticky="nsew")

    def _show_dashboard(self, section):
        if section is not self._asked_about:               # a new result: the old answer was about another one
            self._asked_about = section
            self.question.set("")
            self.answer.configure(text=ASK_HINT, style="Muted.TLabel")
        self.dashboard.show(dashboard(section))
        self.compare_text.grid_remove()
        self.dashboard.grid(row=0, column=0, sticky="nsew")
        self.dashboard.says.grid(row=1, column=0, sticky="ew", pady=(8, 0))

    def _toggle_full(self):
        if self._section is not None:
            (self._show_message(format_report(self._section)) if self.full_text.get()
             else self._show_dashboard(self._section))

    # -- running jobs ----------------------------------------------------------
    def _set_busy(self, busy, message="Ready."):
        for b in self.busy_buttons:
            b.configure(state="disabled" if busy else "normal")
        if not busy and not self.pdf:
            self.pdf_btn.configure(state="disabled")    # the open-PDF button never had a PDF to open
        self.status.configure(text=message)
        self._busy_since, self._busy_msg = (time.time(), message) if busy else (None, message)
        if self._tick_id:                               # one timer only: a session starts several jobs in a row
            self.after_cancel(self._tick_id)
            self._tick_id = None
        if busy:
            self.progress.start(15)
            self._tick()
        else:
            self.progress.stop()

    def _tick(self):
        """While a job runs the status line counts the seconds, so a quiet minute does not look frozen."""
        if self._busy_since is not None:
            self.status.configure(text=f"{self._busy_msg}  {int(time.time() - self._busy_since)} s")
            self._tick_id = self.after(1000, self._tick)

    def _start(self, args, message, done):
        """Run `python <args>` in a thread and call done((code, stdout, stderr)) in the window thread."""
        self._set_busy(True, message)
        env = {**os.environ, "PYTHONWARNINGS": "ignore", "PYTHONIOENCODING": "utf-8"}

        def work():
            try:
                p = subprocess.run([sys.executable, *args], cwd=config.ROOT, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", env=env, timeout=config.UI["job_timeout_s"])
                res = (p.returncode, p.stdout, p.stderr)
            except subprocess.TimeoutExpired:
                res = (-1, "", f"stopped: it ran longer than {config.UI['job_timeout_s']} s")
            self.results.put((done, res))
        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                done, res = self.results.get_nowait()
                done(res)
        except queue.Empty:
            pass
        self.after(150, self._poll)

    # -- compare tab -----------------------------------------------------------
    def run_demo(self):
        self.second.set("")
        self.run_compare()

    def _consent(self, subject):
        """(go on, consent given): a new person is asked about once; someone already stored needs nothing."""
        if not subject or subject in history_store.subjects():
            return True, False
        yes = messagebox.askyesno("Consent", CONSENT_QUESTION.format(name=subject), parent=self)
        return yes, yes

    def run_compare(self):
        first, second = self.first.get().strip(), self.second.get().strip()
        subject = self.subject.get().strip()
        go, consent = self._consent(subject)
        if not go:
            self._show_message(f"Nothing was done: {subject} is only stored after they agreed.")
            return
        args = compare_args(first, second, self._llm_allowed(self.use_llm.get()), subject,
                            self.date.get().strip(), consent, self.use_confidence.get())
        self._summary = summary_file(first)
        self._start(args, "Comparing (the first run loads models, this can take a minute)...", self._compare_done)

    def _compare_done(self, res):
        code, out, err = res
        self._set_busy(False)
        if code != 0:
            self.pdf = self._section = None         # the button must not open the PDF of an earlier run
            self.pdf_btn.configure(state="disabled")
            self._show_message("The comparison did not finish:\n\n" + tail(err or out))
            self.compare_img.set(None)
            return
        section = json.loads(self._summary.read_text())["report"]
        self.pdf, self._section, self._section_file = section["pdf"], section, self._summary
        self.pdf_btn.configure(state="normal")
        if self.full_text.get():
            self._show_message(format_report(section))
        else:
            self._show_dashboard(section)
        self.status.configure(text=f"Done. PDF: {self.pdf}")
        self._show_image()                             # after: it may say why the how-sure map is missing
        if floor_kind_after(section):
            self.floor_kind.set(floor_kind_after(section))
            self.status.configure(text=f"Done. PDF: {self.pdf}. The noise looks smooth: 'Measure noise floor' is "
                                       "now set to smooth noise.")

    def _show_image(self):
        """The heatmap of the result on screen, or its how-sure map when that box is ticked and the comparison
        has one (it was run with "How sure")."""
        ch = (self._section or {}).get("change") or {}
        sure = (ch.get("confidence") or {}).get("png")
        if self.show_confidence.get() and sure:
            self.compare_img.set(sure)
            return
        if self.show_confidence.get() and self._section is not None:
            self.status.configure(text="This result has no how-sure map: tick \"How sure\" and run it again.")
        if self._section is not None:
            self.compare_img.set(ch.get("heatmap_png"), empty="no heatmap: the scans could not be lined up")

    def run_floor(self):
        """Measure the noise floor of the first scan's mesh (simulated, about 20 s): without it a comparison
        cannot say whether a change is above the noise. The noise kind comes from the "Noise floor with" box on
        the Person/Date line (its size is config.SYNTHETIC sensor_noise_mm)."""
        first = self.first.get().strip()
        self._summary = summary_file(first)
        kind = self.floor_kind.get()
        self._start(validation_args(first, noise_kind=kind),
                    f"Measuring the noise floor with {kind} noise (simulated scans, about 20 s)...", self._floor_done)

    def _floor_done(self, res):
        code, out, err = res
        self._set_busy(False)
        self.compare_img.set(None)
        self._section = None
        if code != 0:
            self._show_message("The noise floor could not be measured:\n\n" + tail(err or out))
            return
        self._show_message(format_floor(json.loads(self._summary.read_text())["validation"]))
        self.status.configure(text="Noise floor measured. Run the comparison again to use it.")

    # -- simulated scan session: three jobs in a row, like a real visit ------------------------
    def run_session(self):
        """Act out a real visit with simulated scans: (1) two scan FILES from a head as the chosen scanner,
        (2) the noise floor of the first scan, measured with that scanner's noise, (3) the comparison and the
        report, exactly as for two real files. The first box names the head to scan (blank or an earlier
        simulated scan: the default head). A running log shows each step; the result shows the hidden truth."""
        source = self.first.get().strip()
        if Path(source).name.startswith("sim_"):
            source = ""                                  # never scan a scan: start from a real head again
        self._summary = None
        self._session_log = ""
        self.pdf = self._section = None                  # the PDF button must not open an earlier run's report
        self.pdf_btn.configure(state="disabled")
        self.compare_img.set(None)
        self._show_message("Simulated scan session: nothing here is a real person or a real scanner.\n\n"
                           "Step 1 of 3: capturing two scans with the " + self.preset.get() + "...")
        self._start(session_args(source, self.preset.get()), "Step 1 of 3: scanning twice...", self._session_scanned)

    def _session_scanned(self, res):
        code, out, err = res
        truth = parse_session(out) if code == 0 else None
        if truth is None:
            self._set_busy(False)
            self._show_message("The simulated scans could not be made:\n\n" + tail(err or out))
            return
        first, second = project_path(truth["first"]), project_path(truth["second"])
        self.first.set(first)
        self.second.set(second)
        self._session_log = session_scans_text(truth)
        self._show_message(self._session_log + "\nStep 2 of 3: measuring the noise floor of scan A with the same noise...")
        self._summary = summary_file(first)
        self._start(validation_args(first, truth["noise_mm"], truth["noise_kind"]),
                    "Step 2 of 3: measuring the noise floor (about 20 s)...", self._session_floored)

    def _session_floored(self, res):
        code, out, err = res
        if code != 0:
            self._set_busy(False)
            self._show_message(self._session_log + "\nThe noise floor could not be measured:\n\n" + tail(err or out))
            return
        floor = json.loads(self._summary.read_text())["validation"]["noise_floor_mm"]
        self._session_log += f"Step 2 of 3 done: noise floor {floor:.2f} mm (simulated measurement).\n"
        self._show_message(self._session_log + "\nStep 3 of 3: comparing scan B with scan A and writing the report...")
        first, second = self.first.get().strip(), self.second.get().strip()
        self._summary = summary_file(first)
        self._start(compare_args(first, second, self._llm_allowed(self.use_llm.get()), "", "",
                                 confidence=self.use_confidence.get()),
                    "Step 3 of 3: comparing the two scans (about a minute)...", self._compare_done)

    def _llm_allowed(self, wanted):
        """`wanted`, unless the 3D viewer is open: CLAUDE.md, never the local LLM next to the viewer (4 GB of video
        memory). Every job that can start the model asks here (only Ask did, so a comparison or a history next to the
        open viewer still loaded it). No status note: _start overwrites it at once; the job's own text says which
        source wrote it (template / report's own sentences)."""
        return wanted and not (self._viewer is not None and self._viewer.poll() is None)

    def ask_report(self):
        """Answer a typed question about the result on screen from its summary.json (src.ai.ask, a few seconds)."""
        question = self.question.get().strip()
        # busy: Enter in the box must not start a second job next to a running one (the button is disabled, Enter not)
        if not question or self._section is None or self._section_file is None or self._busy_since is not None:
            return
        # the LOCAL model always answers (the box above only decides about the PDF summary and Gemini): with the box
        # unticked for a talk, Ask fell back to the report's own sentences and looked like preset text
        use_llm = self._llm_allowed(True)
        self._start(ask_args(self._section_file, question, use_llm), "Answering from the report's numbers...",
                    self._ask_done)

    def _ask_done(self, res):
        code, out, err = res
        self._set_busy(False)
        a = parse_answer(out) if code == 0 else None
        if a is None:
            self.answer.configure(text="No answer: " + tail(err or out, 3), style="Warn.TLabel")
            return
        self.answer.configure(text=f"{a['text']}\n(source: {a['source']}" + (f". {a['note']}" if a["note"] else "") + ")",
                              style="TLabel")

    def open_pdf(self):
        if self.pdf and hasattr(os, "startfile"):
            os.startfile(self.pdf)

    def open_viewer(self):
        """The Open3D window is its own process, so it does not block this one. Close it before a new job.
        Its messages go to logs/viewer.log; if it ends within seconds the reason is shown here (it used to
        say 'started' even when the viewer had refused two different heads)."""
        args = ["-m", "src.viewer.demo"] + [v for v in (self.first.get().strip(), self.second.get().strip()) if v]
        log = config.ROOT / "logs" / "viewer.log"
        log.parent.mkdir(exist_ok=True)
        with open(log, "w", encoding="utf-8") as fh:
            proc = self._viewer = subprocess.Popen([sys.executable, *args], cwd=config.ROOT, stdout=fh, stderr=fh)
        self.status.configure(text="Starting the 3D viewer...")
        self.after(4000, lambda: self._viewer_check(proc, log))

    def _viewer_check(self, proc, log):
        if proc.poll() is None:
            self.status.configure(text="The 3D viewer is open in its own window. Close it before a new job.")
        elif proc.returncode == 0:
            self.status.configure(text="3D viewer closed.")
        else:
            self.status.configure(text="The 3D viewer did not start.")
            self._section = None
            self._show_message("The 3D viewer closed at once:\n\n" + tail(log.read_text(encoding="utf-8", errors="replace")))

    # -- history tab -----------------------------------------------------------
    def show_history(self, demo=False):
        subject = self.hist_subject.get().strip()
        if not demo and not subject:
            self._show_text(self.history_text, "Choose or type a person first.")
            return
        self._demo_history = demo
        self._history_subject = subject                # the name box can change while the job runs
        self._start(history_args(subject, demo, self._llm_allowed(self.hist_llm.get())),
                    "Reading the history...", self._history_done)

    def add_folder(self):
        """Folder mode: every scan in a folder compared with the earliest one and added to this person's history
        (src.ai.folder). Dates come from the file names (name_YYYY-MM-DD.ply)."""
        subject = self.hist_subject.get().strip()
        if not subject:
            self._show_text(self.history_text, "Type the person's name first, then choose their folder of scans.\n"
                                               "Put the date in each file name, e.g. anna_2026-01-15.ply.")
            return
        folder = filedialog.askdirectory(initialdir=config.DATA_DIR, title=f"Folder with the scans of {subject}")
        if not folder:
            return
        go, consent = self._consent(subject)
        if not go:
            self._show_text(self.history_text, f"Nothing was done: {subject} is only stored after they agreed.")
            return
        self._demo_history = False
        self._history_subject = subject
        self._show_text(self.history_text, f"Comparing every scan in {folder} with the earliest one...")
        self._start(folder_args(folder, subject, self._llm_allowed(self.hist_llm.get()), consent),
                    "Folder mode: about a minute per scan...", self._folder_done)

    def _stored_person(self):
        """The chosen person if they have a history, else None (and a message saying so)."""
        subject = self.hist_subject.get().strip()
        if subject in history_store.subjects():
            return subject
        self._show_text(self.history_text, "Choose a person who has a history first.")
        return None

    def export_person(self):
        """Everything stored about one person as a CSV file (opens in Excel), for them to take with them."""
        subject = self._stored_person()
        if not subject:
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=f"history_{subject}.csv",
                                            filetypes=[("CSV file", "*.csv")], title=f"Export the history of {subject}")
        if path:
            try:
                n = history_store.export_csv(subject, path)
            except OSError as e:                       # e.g. the file is open in Excel (PermissionError) or a full disk
                self._show_text(self.history_text, f"Could not write {path}:\n{e}\n\nClose the file if it is open "
                                                   "in Excel and try again.")
                return
            self._show_text(self.history_text, f"Wrote {n} rows about {subject} to {path}.\n\nThe file holds face "
                                               f"measurements: give it only to {subject}.")

    def delete_person(self):
        """Delete everything stored under one name, after a clear warning (it cannot be undone)."""
        subject = self._stored_person()
        if not subject:
            return
        n = len(history_store.load(subject)["entries"])
        if not messagebox.askyesno("Delete this person", f"Delete everything stored about {subject}?\n\nThis removes "
                                   f"their {n} history entries, their old backup file, their saved change maps, their trend "
                                   "figure and their time-lapse. It cannot "
                                   "be undone.\n\nPDF reports in reports/ are named after scan files, not people, and "
                                   "are NOT removed: delete those by hand.", icon="warning", parent=self):
            return
        removed = history_store.delete_person(subject)
        self.refresh_subjects()
        self.hist_subject.set("")
        self.history_img.set(None)
        self._timelapse = None                         # its file is gone
        self.timelapse_btn.configure(state="disabled")
        self._show_text(self.history_text, f"Deleted {subject}: " + "; ".join(removed) +
                        "\n\nPDF reports in reports/ were not removed: delete those by hand.")

    def play_timelapse(self):
        """The animated GIF opens in the Windows image viewer (Photos), which plays it; Tk cannot loop a GIF."""
        if self._timelapse and self._timelapse.exists() and hasattr(os, "startfile"):
            os.startfile(self._timelapse)

    def _folder_done(self, res):
        self.refresh_subjects()                        # a new person now has a history
        self._history_done(res)

    def _history_done(self, res):
        code, out, err = res
        self._set_busy(False)
        self._timelapse = None
        self.timelapse_btn.configure(state="disabled")
        if code != 0:
            self._show_text(self.history_text, "The history could not be shown:\n\n" + tail(err or out))
            self.history_img.set(None)
            return
        self._show_text(self.history_text, out.strip())
        if self._demo_history:
            png = config.RESULTS_DIR / Path(config.DEFAULT_MESH).stem / "m7_history.png"
            gif = png.with_name("m7_timelapse.gif")
        else:
            png = config.RESULTS_DIR / f"history_{self._history_subject}.png"
            gif = config.RESULTS_DIR / f"timelapse_{self._history_subject}.gif"
        self.history_img.set(png)
        if str(gif) in out and gif.exists():          # the command says it made it now: not one left from before
            self._timelapse = gif
            self.timelapse_btn.configure(state="normal")


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
