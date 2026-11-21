"""Desktop UI for the face-change prototype (Tkinter: part of Python, nothing to install).

    face3d\\Scripts\\python.exe -m src.ui.app

The window does no measuring itself. Every button runs the same command-line tool you could type
(src.ai.report, src.ai.history, src.viewer.demo) as a SEPARATE process and shows what it wrote.
Why a separate process and not a function call:
  * Open3D's off-screen rendering and MediaPipe should not run on a worker thread of a Tk program.
  * The window stays responsive while a comparison runs (about a minute on this machine).
  * The CLI and the UI can never disagree: there is only one implementation of the measuring.
  * The local language model and the 3D viewer must not use the 4 GB GPU together, so while a job
    runs every button is disabled.

Non-clinical visualisation prototype, never a medical measurement device (said again in the window).
"""
import json
import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

import config

LIMITS = ("Non-clinical visualisation prototype, not a medical device. A change is only meaningful when "
          "it is above the noise floor shown in the report. A simulated change shows the method, not a person.")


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
            if c["above_floor"]:
                judged = ""
            elif ch["noise_floor_mm"] is None:      # no floor: neither "within the noise" nor above it
                judged = "  (no noise floor to judge it)"
            else:
                judged = "  (within the noise)"
            lines.append(f"Largest {label} change: {c['mm']:.1f} mm {c['where']}{judged}")
    lines += ["", section["interpretation"], f"(source: {section['interpretation_source']})"]
    if section.get("interpretation_note"):
        lines.append(section["interpretation_note"])
    if section["simulated"]:
        lines += ["", "The second scan is SIMULATED (a known bump and dent were added on purpose)."]
    return "\n".join(lines)


def tail(text, n=12):
    """The last n lines of a process's output: where its error message is."""
    return "\n".join(text.strip().splitlines()[-n:])


# ----------------------------------------------------------------------------
# The window
# ----------------------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Face change prototype (not a medical device)")
        self.geometry(config.UI["window"])
        self.results = queue.Queue()        # (callback, (code, stdout, stderr)) from the job thread
        self.busy_buttons = []              # disabled while a job runs
        self.pdf = None
        self.first, self.second = tk.StringVar(), tk.StringVar()
        self.subject, self.date = tk.StringVar(), tk.StringVar()
        self.use_llm = tk.BooleanVar(value=config.REPORT["use_local_llm"])
        self.hist_subject = tk.StringVar()
        self.hist_llm = tk.BooleanVar(value=config.UI["history_llm_default"])

        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True, padx=8, pady=(8, 0))
        self.compare_tab, self.history_tab = ttk.Frame(tabs), ttk.Frame(tabs)
        tabs.add(self.compare_tab, text="Compare two scans")
        tabs.add(self.history_tab, text="History of a person")
        self._build_compare()
        self._build_history()

        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=8, pady=4)
        self.status = ttk.Label(bar, text="Ready.")
        self.status.pack(side="left")
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=160)
        self.progress.pack(side="right")
        ttk.Label(self, text=LIMITS, wraplength=1100, foreground="#555").pack(fill="x", padx=8, pady=(0, 8))
        self.after(150, self._poll)

    # -- building --------------------------------------------------------------
    def _button(self, parent, text, command, **grid):
        b = ttk.Button(parent, text=text, command=command)
        b.grid(**grid)
        self.busy_buttons.append(b)
        return b

    def _output(self, parent, row):
        """A read-only text box (left) and an image (right)."""
        text = tk.Text(parent, height=22, width=70, wrap="word", state="disabled", font=("Consolas", 9))
        text.grid(row=row, column=0, columnspan=3, sticky="nsew", padx=6, pady=6)
        image = ttk.Label(parent, text="no image yet", anchor="center")
        image.grid(row=row, column=3, columnspan=2, sticky="nsew", padx=6, pady=6)
        parent.rowconfigure(row, weight=1)
        parent.columnconfigure(2, weight=1)
        parent.columnconfigure(3, weight=1)
        return text, image

    def _build_compare(self):
        f = self.compare_tab
        for row, (label, var) in enumerate((("First scan (reference)", self.first),
                                            ("Second scan (blank = simulated change)", self.second))):
            ttk.Label(f, text=label).grid(row=row, column=0, sticky="w", padx=6, pady=3)
            ttk.Entry(f, textvariable=var, width=62).grid(row=row, column=1, columnspan=3, sticky="ew", padx=6)
            self._button(f, "Browse...", lambda v=var: self._browse(v), row=row, column=4, padx=6)
        ttk.Label(f, text="Person (optional, adds to history)").grid(row=2, column=0, sticky="w", padx=6, pady=3)
        ttk.Entry(f, textvariable=self.subject, width=20).grid(row=2, column=1, sticky="w", padx=6)
        ttk.Label(f, text="Date of second scan YYYY-MM-DD (optional)").grid(row=2, column=2, sticky="e")
        ttk.Entry(f, textvariable=self.date, width=14).grid(row=2, column=3, sticky="w", padx=6)
        ttk.Checkbutton(f, text="Let a language model write the interpretation (Gemini, then Ollama; "
                                "numbers are checked, only numbers are sent)",
                        variable=self.use_llm).grid(row=3, column=0, columnspan=5, sticky="w", padx=6, pady=3)
        row = ttk.Frame(f)
        row.grid(row=4, column=0, columnspan=5, sticky="w", padx=6, pady=3)
        self.run_btn = ttk.Button(row, text="Run comparison", command=self.run_compare)
        self.demo_btn = ttk.Button(row, text="Simulated demo", command=self.run_demo)
        self.pdf_btn = ttk.Button(row, text="Open PDF report", command=self.open_pdf, state="disabled")
        self.viewer_btn = ttk.Button(row, text="Open 3D viewer", command=self.open_viewer)
        self.floor_btn = ttk.Button(row, text="Measure noise floor", command=self.run_floor)
        for b in (self.run_btn, self.demo_btn, self.floor_btn, self.pdf_btn, self.viewer_btn):
            b.pack(side="left", padx=(0, 8))
        self.busy_buttons += [self.run_btn, self.demo_btn, self.floor_btn, self.viewer_btn]
        self.compare_text, self.compare_img = self._output(f, 5)

    def _build_history(self):
        f = self.history_tab
        ttk.Label(f, text="Person").grid(row=0, column=0, sticky="w", padx=6, pady=6)
        self.hist_box = ttk.Combobox(f, textvariable=self.hist_subject, width=28)
        self.hist_box.grid(row=0, column=1, sticky="w", padx=6)
        self._button(f, "Refresh list", self.refresh_subjects, row=0, column=2, sticky="w")
        ttk.Checkbutton(f, text="Let a language model rewrite the trend sentence (off by default: it "
                                "once passed a false claim)",
                        variable=self.hist_llm).grid(row=1, column=0, columnspan=5, sticky="w", padx=6)
        row = ttk.Frame(f)
        row.grid(row=2, column=0, columnspan=5, sticky="w", padx=6, pady=4)
        show = ttk.Button(row, text="Show history", command=self.show_history)
        demo = ttk.Button(row, text="Simulated demo history", command=lambda: self.show_history(demo=True))
        show.pack(side="left", padx=(0, 8))
        demo.pack(side="left")
        self.busy_buttons += [show, demo]
        self.history_text, self.history_img = self._output(f, 3)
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

    @staticmethod
    def _show_image(label, png):
        """PNG shown with Tk's own reader, shrunk by a whole number to fit config.UI['image_max_px']."""
        if not png or not Path(png).exists():
            label.configure(image="", text="no image")
            label.image = None
            return
        img = tk.PhotoImage(file=str(png))
        k = max(1, -(-img.width() // config.UI["image_max_px"]))
        img = img.subsample(k) if k > 1 else img
        label.configure(image=img, text="")
        label.image = img                   # Tk keeps no reference of its own: without this the image vanishes

    # -- running jobs ----------------------------------------------------------
    def _set_busy(self, busy, message="Ready."):
        for b in self.busy_buttons:
            b.configure(state="disabled" if busy else "normal")
        if not busy and not self.pdf:
            self.pdf_btn.configure(state="disabled")    # the open-PDF button never had a PDF to open
        self.status.configure(text=message)
        if busy:
            self.progress.start(15)
        else:
            self.progress.stop()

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
            self.pdf = None                         # the button must not open the PDF of an earlier run
            self.pdf_btn.configure(state="disabled")
            self._show_text(self.compare_text, "The comparison did not finish:\n\n" + tail(err or out))
            self._show_image(self.compare_img, None)
            return
        section = json.loads(self._summary.read_text())["report"]
        self.pdf = section["pdf"]
        self.pdf_btn.configure(state="normal")
        self._show_text(self.compare_text, format_report(section))
        self._show_image(self.compare_img, (section["change"] or {}).get("heatmap_png"))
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
        self._show_image(self.compare_img, None)
        if code != 0:
            self._show_text(self.compare_text, "The noise floor could not be measured:\n\n" + tail(err or out))
            return
        self._show_text(self.compare_text, format_floor(json.loads(self._summary.read_text())["validation"]))
        self.status.configure(text="Noise floor measured. Run the comparison again to use it.")

    def open_pdf(self):
        if self.pdf and hasattr(os, "startfile"):
            os.startfile(self.pdf)

    def open_viewer(self):
        """The Open3D window is its own process, so it does not block this one. Close it before a new job."""
        args = ["-m", "src.viewer.demo"] + [v for v in (self.first.get().strip(), self.second.get().strip()) if v]
        subprocess.Popen([sys.executable, *args], cwd=config.ROOT)
        self.status.configure(text="3D viewer started in its own window.")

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
            self._show_image(self.history_img, None)
            return
        self._show_text(self.history_text, out.strip())
        if self._demo_history:
            png = config.RESULTS_DIR / Path(config.DEFAULT_MESH).stem / "m7_history.png"
        else:
            png = config.RESULTS_DIR / f"history_{self.hist_subject.get().strip()}.png"
        self._show_image(self.history_img, png)


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
