# Project: 3D facial change detection with AI reporting (student prototype)

## Goal

A working prototype that compares two 3D face scans of the same person taken at
different times, shows localized structural change as a signed-distance heatmap
with metrics, and produces an AI-assisted PDF report.
Solo project by Ahmed (first-year applied IT student), deadline mid-December 2026.
Demo: an Open3D viewer script plus a generated PDF report.
This is a non-clinical visualization and tracking prototype, never a medical
measurement device. Be honest about limits everywhere (code comments, README,
reports).

## Scope

* FACE SCANS ONLY for now. Do not build arm or leg support.
* Keep the core (alignment, distance, synthetic harness) free of face-specific
assumptions. Face-specific parts (stable regions, landmarks, thresholds) live
in a `face` profile in `config.py`, so other body parts can be added later.

## Environment

* Windows, PowerShell. NVIDIA GPU with 4 GB VRAM.
* Python 3.11 virtual environment named `face3d`. Packages are listed in
`requirements.txt`.
* Working mesh: `data/head_mm.ply` (millimeters, about 100k triangles, Y axis up,
back of the head may be open). All code assumes millimeters.
* Capture hardware is undecided. Everything must work on meshes and synthetic
data without real scans.
* Paths and thresholds go in `config.py`. Never hardcode them in modules.

## Repo layout

* `src/core/`       load/clean meshes, ICP alignment, signed-distance heatmap
* `src/metrics/`    surface-distance stats, volume difference, face landmark
metrics (MediaPipe), face profile
* `src/synthetic/`  known-bump generator and validation harness
* `src/ai/`         scan quality checker, report writer, history tracker,
anomaly detector
* `src/viewer/`     Open3D demo script
* `tests/`, `notebooks/`, `data/`, `results/`, `reports/`, `models/`

## Milestones (in order)

1. ICP alignment on stable regions (forehead, ears). Test: apply a known
rotation and shift to a mesh and recover it within tolerance.
2. Signed-distance heatmap between two aligned meshes (outward vs inward).
3. Synthetic validation harness: bumps of 1, 2, 3, 5 mm at known locations.
Report size error, location error, and the noise floor (no-change case).
4. Face landmark metrics (3-5 distances). MediaPipe works on 2D images, so
propose to Ahmed how to get landmarks on a mesh (for example render a front
view and map back, or use fixed vertex indices) before building it.
5. AI module, tiers 1-2:

   * Rule-based scan quality check: holes, noise, point density, alignment
residual. Output pass/warn/fail with reasons.
   * PDF report: heatmap images, metrics table, quality verdict, limits section.
6. Open3D viewer demo script.
7. Stretch goals, only if time allows: history tracker (local JSON or SQLite,
optional ArcFace identity check), then anomaly detector.

## Report writer (no paid APIs)

* Layer 1: template-based PDF (jinja2 + reportlab) from computed numbers.
This layer must always work on its own.
* Layer 2: a local LLM through Ollama writes only the short interpretation
paragraph from structured numbers. Model name and host are in `config.py`.
* GPU has 4 GB VRAM: use a ~3B model (default `qwen2.5:3b`, fallback
`qwen2.5:1.5b`), keep prompts short and structured, and never run it at the
same time as the viewer or any GPU training job.
* Validate the LLM text: every number in it must match the computed values.
Otherwise discard it and use the template sentence.
* If Ollama is not running, fall back to Layer 1 and note this in the report.
* Layer 2 may first try a FREE-tier Gemini API (`llm_provider` in `config.py`, key in the
`GEMINI_API_KEY` environment variable, never in the repo). Any failure (no key, 404, 503,
timeout) falls back to Ollama, then to the template. Only the short list of computed
numbers is sent, and the same number check applies to its text.
* Never use any paid API or put a key in the repo. Never send meshes or face images
anywhere. Free tiers may log prompts, so keep prompts to numbers only.
* The AI never claims a diagnosis. Interpretation is descriptive, for example
"3 mm outward change near the left cheek, above the noise floor of 0.8 mm".

## Anomaly detector (stretch)

Pretrained 3D anomaly models are trained on industrial objects and do not
transfer to faces. Instead, train a small point-cloud autoencoder on synthetic
faces and flag regions with high reconstruction error. Always compare against the
simple baseline (signed distance above the noise floor) and report honestly which
one is better.

## Pretrained photo-to-3D models

DECA and MICA are out of scope for this repo (old dependencies, licence and
account requirements). If ever needed, run them in a separate Colab environment,
never in this venv. Photo-based reconstruction must never be used as ground
truth for measurement.

## Definition of done (every milestone)

* pytest tests pass
* A result figure is saved in `results/`
* README updated: what it does and how to run it
* Known limits written down so they can go into the report

## Working style

* Work one milestone at a time. When it is done, stop and report.
* Report format: short summary of changes, the why behind key choices (so Ahmed
can learn and defend them), assumptions made, proposed next step.
* Write docstrings and comments throughout, explaining the reasoning (geometry,
why a threshold was chosen), not just what each line does.

## Git

* Commit after each working step with a clear message and push to origin main.
* Run `git status` first. Never commit meshes, scans, face images, report PDFs,
or model weights. If something sensitive is staged, stop and tell Ahmed.

## Boundaries

* Ask before installing any package not listed in `requirements.txt` (and say
why). Ask before downloading any model file.
* Ask before running anything long or GPU-heavy.
* Never delete files. Move them or ask.

## Python

Always run Python through the project venv: `face3d\Scripts\python.exe`
(for example `face3d\Scripts\python.exe -m pytest`). Never use the system Python
and never install packages outside this venv.

