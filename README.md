# Face Scan: 3D facial change detection prototype

Compares two 3D scans of the same face taken at different times and shows where the surface moved: a colour
map (red outward, blue inward), the size of each change against a measured noise floor, and a PDF report with
a short AI-written summary that is checked number by number.

**A student visualization prototype, not a medical device.** It never gives a diagnosis. Every scan used so
far is simulated from public head models (HUTUBS, TU Berlin, CC BY 4.0).

The full milestone-by-milestone notes (every command, figure, result and limit) are in
[docs/DETAILS.md](docs/DETAILS.md).

## How it works

1. **Line up** the two scans with ICP on parts that rarely change (forehead, ear level), so a real change is not
   hidden by the fit (`src/core/alignment.py`).
2. **Measure** the signed distance of every point to the first scan, outward or inward (`src/core/distance.py`).
3. **Compare with the noise floor**: the largest change the method reports when nothing changed, measured on
   simulated copies of the scan (`src/synthetic/`). Smaller changes are not reported.
4. **Report**: quality check (holes, noise, density, alignment, same person), colour map, per-region volumes and a
   PDF (`src/ai/report.py`). Paths and thresholds are all in `config.py`; all lengths are in millimetres.

## Setup (Windows, PowerShell)

```powershell
py -3.11 -m venv face3d
face3d\Scripts\python.exe -m pip install -r requirements.txt
```

Optional:
- Local language model: install [Ollama](https://ollama.com), then `ollama pull qwen2.5:3b` (about 2 GB, fits 4 GB of
  video memory). Without it the report uses its fixed sentences.
- Free Gemini API for the report summary: put a key in the `GEMINI_API_KEY` environment variable (never in the
  repo). Only the computed numbers are sent, never a scan or an image.
- Head meshes go in `data/` (git-ignored). Prepare a new one (units, axes, cleaning) with
  `face3d\Scripts\python.exe -m src.core.prepare_mesh data\my_head.obj`.

## Run it

```powershell
face3d\Scripts\python.exe -m src.ui.app                         # the desktop app (or double-click launch_ui.bat)
face3d\Scripts\python.exe -m src.ai.report                      # demo: simulated change, PDF in reports/
face3d\Scripts\python.exe -m src.ai.report data\a_mm.ply data\b_mm.ply --subject anna --consent   # saved to a history
face3d\Scripts\python.exe -m src.ai.report --confidence         # also the "how sure" range (30 re-runs)
face3d\Scripts\python.exe -m src.ai.history --demo              # a simulated series of visits
face3d\Scripts\python.exe -m src.ai.ask results\head_mm\summary.json "where did it change most?" --llm
face3d\Scripts\python.exe -m src.viewer.demo                    # Open3D 3D viewer
face3d\Scripts\python.exe -m src.viewer.validation_figure       # bump test and noise floor of one head
face3d\Scripts\python.exe -m pytest                             # 200+ tests; mesh tests skip without data/
```

Do not run the local language model while the 3D viewer is open (4 GB of video memory); the app enforces this.

## Results (simulated scans)

| What | Result |
|---|---|
| Alignment, known move undone | off by about 0.06 degrees and 0.09 mm |
| Bumps found on 58 heads (0.3 mm independent noise) | every 3 and 5 mm bump, 99% of 2 mm, 95% of 1 mm |
| Smooth noise (neighbouring points move together) | noise floor 2-3x higher, most 1 mm bumps missed |
| "How sure" range on fresh simulated scans | 96 of 100 inside a 9-in-10 range |
| Smooth-noise detector (small network) | right on 26 of 26 test sessions |
| Learned methods vs simple rules (3 tasks, 58 heads) | the simple rule was as good or better every time |

## Presentation

`presentation/build_deck.js` builds the talk (16 slides, about 8.5 minutes) and `presentation/make_notes_pdf.py` the
speaker notes. Build steps are in [docs/DETAILS.md](docs/DETAILS.md#presentation-16-slides-about-11-minutes).
Generated decks, renders and PDFs are git-ignored.

## Main limits

- **Simulated scans only.** No real repeat scans exist yet, so real accuracy will be worse than the table above.
- **The noise floor depends on the kind of noise**, and nobody knows yet which kind a real scanner has.
- **Change sizes read low**: each value is averaged over the 30 nearest points (a patch about 15 mm across).
- **Distance is to the nearest surface point**, so sideways shifts and steep slopes are under-measured.
- **The identity check is weak evidence**: the face recognition model was trained on photos, not untextured scans.
- **AI text checks catch wrong numbers and known false claims only**; the fixed sentences are the reliable layer.
- **Thresholds are starting values** tuned on a few heads with simulated noise.
- Only a face profile exists; no arm or leg support yet.

All limits, with their numbers, are in [docs/DETAILS.md](docs/DETAILS.md#known-limits-for-the-report).
