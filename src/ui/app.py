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

Non-clinical visualisation prototype, never a medical measurement device (said again in the window).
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
from tkinter import filedialog, ttk

import config
from src.ui import widgets
from src.ui.widgets import C, Dashboard, ImageView

LIMITS = ("Non-clinical visualisation prototype, not a medical device. A change is only meaningful when "
          "it is above the noise floor shown in the report. A simulated change shows the method, not a person.")
EMPTY = ("Pick a first scan and a second scan from the lists, then press \"Run comparison\".\n\n"
         "No second scan? Press \"Simulated demo\": a known bump and dent are added to the first scan.\n\n"
         "A scan that has not been checked before needs \"Measure noise floor\" once, so that a change can be "
         "judged against the noise.")
HEADLINE = {"pass": "Scans are fine to compare", "warn": "Compare with care", "fail": "Do not rely on this comparison"}


# ----------------------------------------------------------------------------
# Pure helpers (no window needed, tested in tests/test_ui.py)
# ----------------------------------------------------------------------------
def compare_args(first, second, use_llm, subject, date):
    """Arguments after `python` for src.ai.report. A blank first scan means the default mesh and a blank
    second scan means a simulated change (the report's own behaviour). A date only matters with a subject."""
    args = ["-m", "src.ai.report", first or str(config.DEFAULT_MESH)]
    if second:
        args.append(second)
    if not use_llm:
        args.append("--no-llm")
    if subject:
        args += ["--subject", subject]
        if date:
            args += ["--date", date]
    return args


def history_args(subject, demo, use_llm):
    """Arguments after `python` for src.ai.history: a saved person, or the simulated series."""
    return ["-m", "src.ai.history"] + (["--demo"] if demo else [subject]) + (["--llm"] if use_llm else [])


def validation_args(first):
    """Arguments after `python` for src.viewer.validation_figure: the simulated bumps and no-change scans
    that measure the noise floor of the first scan's mesh (it fills the 'validation' part of summary.json)."""
    return ["-m", "src.viewer.validation_figure", first or str(config.DEFAULT_MESH)]


def mesh_choices(dirs=None):
    """The prepared meshes to offer in the lists: every .ply in data/ and in the prepared HUTUBS folder,
    as paths relative to the project (what the command line takes)."""
    out = []
    for d in dirs or (config.DATA_DIR, config.HUTUBS_DIR):
        for p in sorted(Path(d).glob("*.ply")) if Path(d).exists() else []:
            try:
                out.append(str(p.relative_to(config.ROOT)))
            except ValueError:
                out.append(str(p))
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
        for label in ("outward", "inward"):
            c = ch[label]
            kind, _ = judged(ch, label)
            note = {"above": "", "unknown": "  (no noise floor to judge it)", "within": "  (within the noise)"}[kind]
            lines.append(f"Largest {label} change: {c['mm']:.1f} mm {c['where']}{note}")
    lines += ["", section["interpretation"], f"(source: {section['interpretation_source']})"]
    if section.get("interpretation_note"):
        lines.append(section["interpretation_note"])
    if section["simulated"]:
        lines += ["", "The second scan is SIMULATED (a known bump and dent were added on purpose)."]
    return "\n".join(lines)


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
            cards.append({"title": f"Largest {label} change", "value": f"{ch[label]['mm']:.1f} mm",
                          "note": where[:1].upper() + where[1:], "badge": badge, "kind": kind})
    source = f"Source: {section['interpretation_source']}" + (f". {section['interpretation_note']}"
                                                              if section.get("interpretation_note") else "")
    return {"verdict": verdict, "headline": HEADLINE[verdict], "reason": reason, "cards": cards,
            "checks": [(c["scan"], c["name"], c["verdict"], c["reason"]) for c in q["checks"]],
            "says": section["interpretation"], "source": source, "simulated": bool(section["simulated"])}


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
        self._busy_since = None
        self.first, self.second = tk.StringVar(), tk.StringVar()
        self.subject, self.date = tk.StringVar(), tk.StringVar()
        self.use_llm = tk.BooleanVar(value=config.REPORT["use_local_llm"])
        self.full_text = tk.BooleanVar(value=False)
        self.hist_subject = tk.StringVar()
        self.hist_llm = tk.BooleanVar(value=config.UI["history_llm_default"])

        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True, padx=px(10), pady=(px(10), 0))
        self.compare_tab, self.history_tab = ttk.Frame(tabs), ttk.Frame(tabs)
        tabs.add(self.compare_tab, text="Compare two scans")
        tabs.add(self.history_tab, text="History of a person")
        self._build_compare(px)
        self._build_history(px)

        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=px(10), pady=px(6))
        self.status = ttk.Label(bar, text="Ready.")
        self.status.pack(side="left")
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=px(160))
        self.progress.pack(side="right")
        limits = ttk.Label(self, text=LIMITS, style="Muted.TLabel", wraplength=px(1100), width=1)
        limits.pack(fill="x", padx=px(10), pady=(0, px(10)))
        limits.bind("<Configure>", lambda e: limits.configure(wraplength=max(e.width - 4, 100)))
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
        ttk.Checkbutton(top, text="Let a language model write the interpretation (Gemini, then Ollama; "
                                  "numbers are checked, only numbers are sent)",
                        variable=self.use_llm).grid(row=3, column=0, columnspan=3, sticky="w", pady=px(3))

        row = ttk.Frame(f)
        row.grid(row=1, column=0, columnspan=2, sticky="ew", padx=px(10), pady=px(8))
        self.run_btn = ttk.Button(row, text="Run comparison", style="Primary.TButton", command=self.run_compare)
        self.demo_btn = ttk.Button(row, text="Simulated demo", command=self.run_demo)
        self.floor_btn = ttk.Button(row, text="Measure noise floor", command=self.run_floor)
        self.pdf_btn = ttk.Button(row, text="Open PDF report", command=self.open_pdf, state="disabled")
        self.viewer_btn = ttk.Button(row, text="Open 3D viewer", command=self.open_viewer)
        for b in (self.run_btn, self.demo_btn, self.floor_btn):
            b.pack(side="left", padx=(0, px(8)))
        for b in (self.viewer_btn, self.pdf_btn):
            b.pack(side="right", padx=(px(8), 0))
        ttk.Checkbutton(row, text="Full text", variable=self.full_text, command=self._toggle_full).pack(
            side="right", padx=(px(8), px(16)))
        self.busy_buttons += [self.run_btn, self.demo_btn, self.floor_btn, self.viewer_btn]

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
        self._show_message(EMPTY)

    def _build_history(self, px):
        f = self.history_tab
        f.columnconfigure(1, weight=1)
        f.rowconfigure(3, weight=1)
        ttk.Label(f, text="Person").grid(row=0, column=0, sticky="w", padx=px(10), pady=px(10))
        self.hist_box = ttk.Combobox(f, textvariable=self.hist_subject, width=28)
        self.hist_box.grid(row=0, column=1, sticky="w")
        self._button(f, "Refresh list", self.refresh_subjects, row=0, column=2, sticky="w", padx=px(8))
        ttk.Checkbutton(f, text="Let a language model rewrite the trend sentence (off by default: it "
                                "once passed a false claim)",
                        variable=self.hist_llm).grid(row=1, column=0, columnspan=3, sticky="w", padx=px(10))
        row = ttk.Frame(f)
        row.grid(row=2, column=0, columnspan=3, sticky="w", padx=px(10), pady=px(8))
        show = ttk.Button(row, text="Show history", style="Primary.TButton", command=self.show_history)
        demo = ttk.Button(row, text="Simulated demo history", command=lambda: self.show_history(demo=True))
        show.pack(side="left", padx=(0, px(8)))
        demo.pack(side="left")
        self.busy_buttons += [show, demo]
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
        d = config.HISTORY["dir"]
        self.hist_box["values"] = sorted(p.stem for p in d.glob("*.json")) if d.exists() else []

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
        if busy:
            self.progress.start(15)
            self._tick()
        else:
            self.progress.stop()

    def _tick(self):
        """While a job runs the status line counts the seconds, so a quiet minute does not look frozen."""
        if self._busy_since is not None:
            self.status.configure(text=f"{self._busy_msg}  {int(time.time() - self._busy_since)} s")
            self.after(1000, self._tick)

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

    def run_compare(self):
        first, second = self.first.get().strip(), self.second.get().strip()
        args = compare_args(first, second, self.use_llm.get(), self.subject.get().strip(), self.date.get().strip())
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
        self.pdf, self._section = section["pdf"], section
        self.pdf_btn.configure(state="normal")
        if self.full_text.get():
            self._show_message(format_report(section))
        else:
            self._show_dashboard(section)
        self.compare_img.set((section["change"] or {}).get("heatmap_png"),
                             empty="no heatmap: the scans could not be lined up")
        self.status.configure(text=f"Done. PDF: {self.pdf}")

    def run_floor(self):
        """Measure the noise floor of the first scan's mesh (simulated, about 20 s): without it a comparison
        cannot say whether a change is above the noise."""
        first = self.first.get().strip()
        self._summary = summary_file(first)
        self._start(validation_args(first), "Measuring the noise floor (simulated scans, about 20 s)...", self._floor_done)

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
            proc = subprocess.Popen([sys.executable, *args], cwd=config.ROOT, stdout=fh, stderr=fh)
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
        self._start(history_args(subject, demo, self.hist_llm.get()), "Reading the history...", self._history_done)

    def _history_done(self, res):
        code, out, err = res
        self._set_busy(False)
        if code != 0:
            self._show_text(self.history_text, "The history could not be shown:\n\n" + tail(err or out))
            self.history_img.set(None)
            return
        self._show_text(self.history_text, out.strip())
        if self._demo_history:
            png = config.RESULTS_DIR / Path(config.DEFAULT_MESH).stem / "m7_history.png"
        else:
            png = config.RESULTS_DIR / f"history_{self.hist_subject.get().strip()}.png"
        self.history_img.set(png)


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
