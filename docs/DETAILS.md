# Face Scan: full project notes

The long, milestone-by-milestone notes (every command, figure, number and known limit). The short overview is
[README.md](../README.md). Paths below are relative to the repo root.

Student prototype that compares two 3D face scans of the same person taken at
different times and shows localized structural change. **It is a non-clinical
visualization and tracking tool, not a medical measurement device.**

All code uses millimeters and the project venv (`face3d`, Python 3.11).

## Status

| Milestone | State |
|---|---|
| 1. ICP alignment on stable regions | done (see below) |
| 2. Signed-distance heatmap | done (see below) |
| 3. Synthetic validation harness | done (see below) |
| 4. Face landmark metrics | done (see below) |
| 5. Scan quality check and PDF report | done (see below) |
| 6. Open3D demo viewer | done (see below) |
| 7a. History tracker and identity check (stretch) | done (see below) |
| 7b. Anomaly detector (stretch) | done (see below): the simple baseline is better |
| 8. AI extensions: trend paragraph, second anomaly experiment, learned quality checker, change-type classifier | done (see below): in all three comparisons the simple method is as good or better |

## Milestone 1: ICP alignment

What it does: aligns scan A onto scan B using only regions that should not change
(upper forehead/skull and the ear-level sides of the head), so real change is not
absorbed by the alignment.

- `src/core/mesh_io.py` load, clean and describe meshes (`load_mesh`, `clean_mesh`, `mesh_stats`)
- `src/core/orientation.py` finds which way the face looks (nose-tip test)
- `src/core/alignment.py` start guess (top of the head), stable-region selection, point-to-plane ICP,
  and an alarm: it raises "alignment failed" instead of returning a wrong alignment
- `config.py` every path and threshold (`ICP`, `PROFILES["face"]`, `MESH_SCALES`, `FACE_AXIS`, `PREPARE`)

Run the tests and the figure from the repo root:

```powershell
face3d\Scripts\python.exe -m pytest
face3d\Scripts\python.exe -m src.viewer.alignment_figure [mesh]   # results/<mesh name>/m1_alignment.png
```

The real head meshes are private (git ignores `data/*`). On a copy of the repo without them the
tests that need a mesh are SKIPPED with the reason (about 45 of 66), not failed; the rest still run.

Tests recover known rotations (up to 15 degrees) and shifts (up to 15 mm) within
0.5 degrees / 0.5 mm, also with 0.3 mm noise and with a 5 mm bump outside the
stable regions.

## Milestone 2: signed-distance heatmap

What it does: for every vertex of the later scan (already aligned onto the earlier
one) it computes the distance to the earlier surface, with a sign: **positive /
red = the later surface is outward** of the earlier one, **negative / blue =
inward**. Colors are symmetric around 0 and saturate at +-3 mm (`HEATMAP` in
`config.py`). Vertices with no counterpart within 15 mm are gray and excluded.

- `src/core/distance.py` `signed_distance`, `distance_colors`, `colorize_mesh`
- `src/metrics/surface_stats.py` `distance_stats` (mean, mean |d|, rms, p95, extremes, fractions)

The sign comes from the reference surface normal at the closest point, not from
Open3D's inside/outside test, because that test needs a watertight mesh and head
scans are open.

```powershell
face3d\Scripts\python.exe -m pytest
face3d\Scripts\python.exe -m src.viewer.heatmap_figure [mesh]   # results/<mesh name>/m2_heatmap.png
```

Typical use (aligned = later scan after `icp_align`):

```python
result = icp_align(later, earlier)
later.transform(result.transform)
d = signed_distance(later, earlier)          # d.signed_mm, d.valid
stats = distance_stats(d.signed_mm)
```

Tests: analytic sphere cases (+2 mm out, -2 mm in, identical = 0, flipped winding,
far vertices invalid), uniform +-2 mm shell on the head, and a +-3 mm cheek bump
pushed through move -> align -> distance (recovered within 0.8 mm, correct sign).
In the demo figure (simulated change) a 3 mm bump reads 2.9 mm, a 2 mm dent reads 2.1 mm.

## Preparing other meshes

`src/core/prepare_mesh.py` converts a raw head or bust mesh (OBJ, PLY, STL...) into
the working format every module assumes: **millimeters, Y up, face looking along +Z,
one connected surface, triangles only, at most 100k of them, centered**.

```powershell
face3d\Scripts\python.exe -m src.core.prepare_mesh data\female_head.obj
face3d\Scripts\python.exe -m src.viewer.view_mesh data\female_head_mm.ply --regions --nose
```

It writes `data/<name>_mm.ply` (never overwrites without `--force`) and a check
figure `results/prepare_<name>_mm.png`, and prints what it decided plus a WARNINGS
list. Options: `--units mm|cm|m|in` (default: read from the file header, else guessed
from the size), `--up +z` and `--face -y` (axes of the *input* file, to override the
detection), `--keep-all-components`, `--out`, `--no-figure`, `--force`.

What it does, in order: units to mm, clean-up, keep only the largest piece (drops
eyeballs/teeth), detect up (shoulders are bigger than the head, on either side of
the neck), find the neck, detect the face direction on the head part only (nose test),
rotate (a pure rotation, never a mirror, so left/right stay correct), decimate, center,
then check head width, vertex spacing and the number of vertices in each stable region.

`data/female_head.obj` (Maya export, centimeters, Z up, face towards -Y, 11 loose
pieces) is prepared correctly: ICP recovers known motions on it to 0.05 degrees /
0.3 mm, and the stable regions land on skull and ears.

New meshes get a scale of 1.0 automatically. Only files listed in `MESH_SCALES` in
`config.py` (currently the legacy `head_mm.ply`) are rescaled on load.

## Running the figures on other meshes and comparing them

Both figure scripts take any prepared mesh (default: `data/head_mm.ply`) and write to
their own folder `results/<mesh name>/` (`m1_alignment.png`, `m2_heatmap.png` and
`summary.json` with the numbers), so meshes never overwrite each other and nothing
depends on what other folders contain. `--out-dir` picks another folder.

```powershell
face3d\Scripts\python.exe -m src.viewer.alignment_figure data\female_head_mm.ply
face3d\Scripts\python.exe -m src.viewer.heatmap_figure   data\female_head_mm.ply
face3d\Scripts\python.exe -m src.viewer.compare_meshes                  # one table, all meshes
face3d\Scripts\python.exe -m src.viewer.compare_meshes --csv results\comparison.csv
```

The heatmap demo places its simulated +3 mm bump and -2 mm dent from the head's own
proportions (not fixed millimeter offsets), so it works on heads of any size. All
numbers in the comparison come from simulated changes on each mesh itself: they show
how the pipeline behaves on different meshes, not accuracy on real scans.

## Mesh viewer

Quick interactive look at one mesh (`src/viewer/view_mesh.py`, Open3D window; the
two-scan demo viewer is milestone 6 below).

```powershell
face3d\Scripts\python.exe -m src.viewer.view_mesh                       # data/head_mm.ply
face3d\Scripts\python.exe -m src.viewer.view_mesh --regions --nose      # with overlays
face3d\Scripts\python.exe -m src.viewer.view_mesh path\to\other.ply
```

Mouse: left-drag rotate, wheel zoom, ctrl+left-drag pan; `Q`/`Esc` closes. Axes are
always drawn (X red, Y green, Z blue). `--regions` colors the stable regions (red =
forehead box, green = right ear area, blue = left ear area); `--nose` marks the
detected nose tip and prints the detected face direction. The per-file scale from
`MESH_SCALES` in `config.py` is applied on load. Do not run it together with GPU-heavy jobs.

## Milestone 3: synthetic validation harness

What it does: answers "how small a change can the pipeline find, and how well?" with a known
ground truth. Bumps of 1, 2, 3 and 5 mm are added to a mesh at four places (right cheek,
left cheek, chin, top of the head = an area used for alignment); each simulated scan gets
random rigid motion and sensor noise, goes through the real alignment + signed distance,
and is compared with the truth. A no-change case gives the **noise floor**.

- `src/synthetic/bumps.py` smooth cosine bumps along the surface normals (any mesh)
- `src/synthetic/sites.py` face-specific bump places, from head proportions and the face profile; the chin
  is found from the edge under the chin (see below)
- `src/synthetic/harness.py` the experiment (generic: takes sites as input), measures size error,
  location error, noise floor, detection
- `src/viewer/validation_figure.py` plain-language figure + `m3_trials.csv` + summary
- settings: `SYNTHETIC` in `config.py` (heights, radius, noise, repeats, smoothing)

```powershell
face3d\Scripts\python.exe -m pytest
face3d\Scripts\python.exe -m src.viewer.validation_figure [mesh]          # about 10-20 s
face3d\Scripts\python.exe -m src.viewer.validation_figure [mesh] --quick  # fast check
face3d\Scripts\python.exe -m src.viewer.compare_meshes                    # all meshes in one table
```

How a bump is measured: the signed-distance field is averaged over the 30 nearest vertices;
its strongest point on the head is the *found location*; the *found height* is a
least-squares fit of the known bump shape at that location. The *noise floor* is the
largest false change seen anywhere on the head in 20 scans of an unchanged head. A bump
counts as *found* if its smoothed peak exceeds the noise floor, has the right sign and is
within one bump radius of the truth.

Results (0.3 mm simulated sensor noise, 12 scans per size, `results/<mesh>/`):

| mesh | noise floor | 1 / 2 / 3 / 5 mm bumps read as | all found | typical position error |
|---|---|---|---|---|
| `head_mm.ply` | 0.62 mm | 0.98 / 1.95 / 2.90 / 4.82 mm | 12 of 12 at every size | 0.0 - 1.8 mm |
| `female_head_mm.ply` | 0.54 mm | 1.12 / 2.09 / 3.08 / 5.06 mm | 12 of 12 at every size | 0.0 - 1.5 mm |

## Milestone 4: face landmark distances

What it does: finds named points on the face (eye corners, mouth corners, nose tip, nose wings, chin) and
measures five distances in mm: between the outer eye corners, mouth width, nose width, how far the nose tip
stands in front of the eye/mouth-corner plane, and nose tip to chin. MediaPipe works on photos, so the mesh
is first rendered from the front like a photo (Open3D CPU ray casting, smooth shading, no GPU); each
landmark pixel is then cast back onto the mesh, which gives an exact 3D point (the depth is the scan's own,
MediaPipe's z is never used). All five distances are rigid-motion invariant, so a scan can be in any pose.

- `src/metrics/landmarks.py` render, detect, back-project, metrics (`render_front`, `LandmarkDetector`, `landmark_metrics`)
- `src/synthetic/landmark_harness.py` repeatability (the landmark noise floor) and a known mouth-stretch check
- `src/viewer/landmark_figure.py` plain-language figure + `landmarks` section of `summary.json`
- settings: `LANDMARKS` and `PROFILES["face"]["landmarks"]` / `["landmark_metrics"]` in `config.py`

One-time setup: the model is not in git. Download it into `models/` (git-ignored); the size is 3,758,596
bytes and the sha256 of the file used for the results below is in `config.LANDMARKS["model_sha256"]`:

```powershell
curl.exe -L -o models\face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
```

The license was not read on Google's own page: third-party mirrors state Apache 2.0, which is unverified.
Detection runs locally on the CPU; no mesh or image is uploaded. Without the model the landmark tests are
skipped and `LandmarkDetector()` raises a clear error.

```powershell
face3d\Scripts\python.exe -m pytest
face3d\Scripts\python.exe -m src.viewer.landmark_figure [mesh]   # results/<mesh name>/m4_landmarks.png (10-20 s)
```

Results (20 simulated scans of the same face, 0.3 mm noise + random motion; "+-" = the largest deviation from
the mean, the landmark noise floor; usable = at most 3 mm):

| distance | `head_mm.ply` | `female_head_mm.ply` |
|---|---|---|
| outer eye corners | 70.5 mm +-1.4 usable | 87.5 mm +-2.3 usable |
| mouth width | 41.2 mm +-2.0 usable | 46.7 mm +-2.5 usable |
| nose width | 33.2 mm +-1.8 usable | 35.7 mm +-1.4 usable |
| nose tip stands out | 33.6 mm +-2.1 usable | 31.0 mm +-2.1 usable |
| nose tip to chin | 100.0 mm +-35.7 **not usable** | 73.4 mm +-4.0 **not usable** |
| scans where a face was found | 20 of 20 | 20 of 20 |
| follows a real mouth widening | about 21% | about 18% |

Findings worth defending: the detector finds a face in untextured gray renders (it was not obvious it would);
Open3D's pixel grid is mirrored left-to-right (found when a landmark meant to be on the subject's right came
out at +X), so the render flips both axes and a test guards it; flat per-triangle shading made noisy scans
grainy and lost the face in 1 of 5, smooth shading fixed most of it (57 of 60 found in an earlier run);
on `head_mm` the neck line sits at jaw level and cut the chin out of the picture, a strip below it fixes that
(usable distances out of 10: no strip 7, strip 8, a second pass re-framed on the face 6, so the second pass
was dropped).

## Milestone 5: scan quality check and PDF report

What it does: checks whether two scans are good enough to compare, compares them, and writes a PDF with
the quality verdict, the heatmap, a metrics table, the landmark distances, one interpretation paragraph
and a limits section.

- `src/ai/quality.py` rule-based check, pass / warn / fail with a reason for every rule (`check_scan`,
  `check_alignment`, `overall_verdict`); thresholds in `QUALITY` in `config.py`
- `src/ai/report.py` compare two scans, heatmap picture, interpretation text, PDF (`compare_scans`,
  `interpretation`, `write_pdf`); settings in `REPORT` in `config.py`

```powershell
face3d\Scripts\python.exe -m pytest
face3d\Scripts\python.exe -m src.ai.report --no-llm                        # demo on head_mm.ply (~15 s)
face3d\Scripts\python.exe -m src.ai.report data\female_head_mm.ply --no-llm
face3d\Scripts\python.exe -m src.ai.report data\scan1_mm.ply data\scan2_mm.ply   # two real scans
```

With one mesh the second scan is simulated (+3 mm on the subject's right cheek, -2 mm on the left, 0.3 mm
noise, random motion) and the report says so. Output: `reports/<first>_vs_<second>.pdf` (git-ignored),
`results/<first>/m5_heatmap.png` and the `report` section of `summary.json`. The noise floor and the
landmark jitter are read from that `summary.json`, so run `validation_figure` and `landmark_figure` on the
first scan before the report; without them the report says a change cannot be judged.

The four quality rules (the overall verdict is the worst one):

| rule | what is measured | warn | fail | why these numbers |
|---|---|---|---|---|
| holes | missing area inside the surface / surface area | 0.2% | 2% | about one 22 mm hole / one 70 mm hole on a bust |
| noise | median distance of a vertex from the average of its neighbours | 0.3 mm | 0.75 mm | = 0.4 mm / 1 mm noise per point; the validation assumed 0.3 mm |
| point density | vertex spacing | 3 mm | 6 mm | changes are averaged over 30 points: a 9 mm / 19 mm patch against a 20 mm bump |
| alignment | residual on the stable regions | 1 mm | 2.5 mm | leftover misalignment shows up as fake change |

A fifth line, "identity", is added when the ArcFace model file is present (milestone 7a below); it can only
warn.

The biggest opening of a mesh is taken as the place where the scan ends (under the bust), not as a hole, when
it is at least 95 mm wide. A failed alignment (`icp_align` raises) is not a crash: it becomes the "fail"
verdict and the PDF is written without a heatmap.

The interpretation paragraph has two layers. Layer 1 is a fixed sentence filled with the computed numbers
(jinja2) and always works. Layer 2 (leave out `--no-llm`) asks a language model to write the paragraph.
With `llm_provider = "gemini"` in `config.py` (the default) it first tries the free-tier Gemini API
(`gemini-3.5-flash-lite`, key in the `GEMINI_API_KEY` environment variable), then a local model through
Ollama (`qwen2.5:3b`, then `1.5b`). With `"ollama"` nothing leaves the computer. In both cases the model sees
only a few lines of numbers, never a mesh or image; note that free API tiers may log prompts. Its text is
used only if every number in it is one of the computed numbers, it has at most three sentences and no
diagnosis word; otherwise, or when no model is reachable, the Layer 1 sentence is used and the report says
why. Do not run the local model together with the viewer (4 GB of video memory). The free Gemini tier
can answer 503 (busy) or drop a model name (the 2.5 models already return 404), so the fallback matters.

Demo results (simulated second scan, noise floor from milestone 3):

| | `head_mm.ply` | `female_head_mm.ply` |
|---|---|---|
| quality verdict | pass | pass |
| alignment residual | 0.55 mm | 0.60 mm |
| largest outward change (added +3 mm) | 2.4 mm near the right cheek | 2.5 mm near the right cheek |
| largest inward change (added -2 mm) | 1.7 mm near the left cheek | 1.5 mm near the left cheek |

### Change per region and volume

The report, the window and the history also say WHERE and HOW MUCH. The head is split around five named
places (right cheek, left cheek, chin, nose, top of the head; every point belongs to the nearest one within
40 mm, the rest is "rest of the head"), and for each region the PDF table "Change per region" gives its
area, the peak change each way, the area above the noise floor and the volume of the change in ml.

- `src/metrics/surface_stats.py` `vertex_areas`, `region_labels`, `region_change` (nothing face-specific)
- `src/synthetic/sites.py` `face_regions` (the face's region centres)
- `src/viewer/volume_figure.py` checks the volume against a known bump: `results/<mesh>/m8_volume.png`

```powershell
face3d\Scripts\python.exe -m src.viewer.volume_figure                       # about 5 s
face3d\Scripts\python.exe -m src.viewer.volume_figure data\female_head_mm.ply
```

How the volume is computed: each point stands for a third of the area of its triangles; distance (mm) x area
(mm²) is a thin slab of volume, and adding them up gives mm³ (1000 mm³ = 1 ml). Only the points whose change
is above the noise floor are added. Why: adding everything was closer to the truth for a bump, but with no
change at all it invented up to 0.4 ml per region (chin -0.28 ml, top of the head +0.26 ml on average, from
the nearest-point distance on curved parts), which would read as a change. Counted above the floor, 20
no-change scans gave 0.00 ml on both heads. The price: the faint rim of a change is not counted.

Volume found against volume added (bump of 20 mm radius on the right cheek, 0.3 mm noise, 3 scans each):

| added | `head_mm` | `female_head_mm` |
|---|---|---|
| +1 mm (0.38 ml) | 22% | 63% |
| +2 mm (0.76 ml) | 64% | 91% |
| +3 mm (1.13 ml) | 74% | 97% |
| +5 mm (1.89 ml) | 83% | 103% |
| -3 mm dent | 79% | 70% |

In the demo report the right cheek region holds 0.95 ml outward (1.13 ml was added) and the left cheek
0.51 ml inward (0.76 ml added); every other region 0.00 ml.

## Milestone 6: demo viewer

What it does: lines the second scan up onto the first and shows it in an Open3D window, colored by how far
each point moved (red = outward, blue = inward, full color at +-3 mm). You can turn it around and switch
between the heatmap and the two plain scans. `src/viewer/demo.py` (`build_scene`, `show`, `screenshot`);
settings in `VIEWER` in `config.py`.

```powershell
face3d\Scripts\python.exe -m src.viewer.demo                                  # head_mm.ply, simulated change
face3d\Scripts\python.exe -m src.viewer.demo data\scan1_mm.ply data\scan2_mm.ply
face3d\Scripts\python.exe -m src.viewer.demo --screenshot                     # no window: results/<first>/m6_viewer.png
```

Keys: `1` heatmap, `2` first scan, `3` second scan (lined up), `Q`/`Esc` close. Mouse: left-drag rotate,
wheel zoom, ctrl+left-drag pan. With one mesh the second scan is the same simulated change as in the PDF
report, and the console says so.

A yellow ball marks the strongest outward change and a green ball the strongest inward change. A ball is
drawn only when the change is above the noise floor of the first scan (read from `summary.json`, so run
`validation_figure` first); without a noise floor nothing is marked, because pointing at measurement noise
would look like a finding. The sizes printed in the console are computed by the same function as the PDF
report (`report.measure_change`), so the viewer and the report cannot disagree.

Why the scene is built separately from the window (`build_scene`): it can be tested without a display.
Do not run the viewer together with the local LLM (4 GB of video memory).

## Milestone 7a: history tracker (stretch)

What it does: keeps the numbers of every comparison of one person and shows how the change developed over
time. `src/ai/history.py` (`add_entry`, `load`, `table`, `save_trend`); settings in `HISTORY` in `config.py`.

```powershell
face3d\Scripts\python.exe -m src.ai.report data\scan1_mm.ply data\scan2_mm.ply --subject anna --date 2026-11-16
face3d\Scripts\python.exe -m src.ai.history anna       # table + results/history_anna.png
face3d\Scripts\python.exe -m src.ai.history --demo     # simulated series, results/head_mm/m7_history.png (~1 min)
```

`--subject` on the report adds that comparison to the person's history in the SQLite database
`data/history/history.db` (`src/ai/history_store.py`); `--date` is the day of the second scan (default today).
The database holds face measurements of people and sits inside `data/`, which git ignores. Only numbers are
stored, never meshes or pictures.

The trend picture has three panels: the largest outward/inward change of every scan against the noise-floor band,
the **volume above the noise floor per region** (outward + inward, ml; regions with 0 ml in every scan are named
above the panel instead of drawn on top of each other; scans without a noise floor are gaps), and the landmark
distances. In the simulated demo only the right cheek gains volume: 0, 0.07, 0.47, 0.89 ml for the 0-3 mm swelling.

Why these choices:

- **SQLite, after starting with one JSON file per person.** SQLite comes with Python (nothing installed, no
  server, one file). Every person is in one place, a save is one transaction (a crash never leaves half a
  record), the table key (person, later scan, date) enforces the replace rule below, and any SQLite tool
  (e.g. DB Browser for SQLite) can search it. Two tables: `people` (name, first scan) and `entries` (one row
  per comparison: date, later scan, verdict, largest outward / inward change, noise floor, and the whole
  record as JSON). The old `data/history/*.json` files were read in once when the database was created
  (all three people checked: identical) and are kept as a backup; they are no longer read.
- **One baseline per history.** Every entry is a later scan against the same first scan; an entry measured
  against a different first scan is refused, because the numbers would not form one series.
- **Analysing the same later scan again with the same date replaces its entry**, so a re-run does not double
  a point. The date is part of the rule so that two visits whose files share a name can never overwrite each
  other; pass `--date` when a report is re-run on another day.
- **A refused entry stops before the comparison** (bad subject name, bad date, different first scan), not
  after the PDF has been written.
- **A failed comparison is kept** and drawn as a cross, so a missing visit is visible instead of silently gone.
- **Landmark distances marked "not usable" by the report are left out** (on `head_mm.ply` nose-to-chin jitters
  by about 35 mm under the beard and would swamp the picture).

Demo result (`head_mm.ply`, swelling on the right cheek growing 0, 1, 2, 3 mm over four simulated visits,
noise floor 0.62 mm): the largest outward change read 0.4 (inside the noise band), 0.8, 1.6 and 2.4 mm. The
inward change stayed inside the noise band at every visit, as it should.

**Trend paragraph (milestone 8).** `src.ai.history` also prints a short description of the series
(`trend_paragraph`): a fixed sentence built from the stored numbers. With `--llm` the local LLM may rewrite
it; its text is kept only if every number in it is one of the numbers it was given. The model gets the
numbers without dates and scan numbers, because every extra number in the facts is one more number the check
would let through.

The LLM is **off by default here**, unlike in the report, because of what the first real run (`qwen2.5:3b`,
the demo series) showed: the model wrote that all four outward changes, including the 0.4 mm one, were "above
the noise floor of 0.6 mm", and named a place for a scan it had been given no place for. Every number was
right, so the text passed the check. The facts now carry a verdict with every value ("0.4 mm (within the
noise floor)"), and the second run was correct, but one correct run proves nothing: read the LLM's paragraph
against the table.

### Identity check (ArcFace)

What it does: asks a face recognition network whether the two scans look like the same person, and adds the
answer as a fifth line ("identity") to the quality checks of every report. `src/ai/identity.py` (`crop`,
`embedding`, `similarity`), `check_identity` in `src/ai/quality.py`; settings in `IDENTITY` in `config.py`.
It runs inside `src.ai.report`; there is nothing extra to start.

How it works: ArcFace turns a 112x112 face picture into 512 numbers so that pictures of one person point in
nearly the same direction. It needs a photo, so it reuses the front render and the MediaPipe landmarks of
milestone 4: the render is rotated, scaled and cropped until eyes, nose tip and mouth corners sit where
ArcFace expects them. The check is the cosine similarity of the two results against `min_similarity`.

Setup (once, by hand): download `buffalo_l.zip` (289 MB, URL in `config.IDENTITY`) and put only
`w600k_r50.onnx` (174 MB) into `models/`. The network runs on the CPU through OpenCV, which is already
installed: no new package and no GPU. Without the file the report is still written and says the check was
not run. Licence of the model: non-commercial research only.

Why these choices:

- **It can only warn, never fail, and the history stores a mismatch instead of refusing it** (flagged
  `DIFFERENT PERSON?` in the table). On untextured renders the check is weak evidence, and a comparison of
  the right person must not be thrown away because of it.
- **Embeddings are never written to disk.** Only the similarity number goes into the history.

Measured on the three prepared heads (`head_mm`, `female_head_mm`, `ten24_head_mm`):

| pairs | similarity |
|---|---|
| same head, re-scanned with simulated noise, motion and a 3 mm cheek change (15 pairs) | 0.82 - 0.94 |
| different heads (108 pairs) | 0.04 - 0.55 |

`min_similarity = 0.68` is the middle of the gap.

```powershell
face3d\Scripts\python.exe -m src.viewer.identity_figure     # results/identity.png (every data\*_mm.ply)
```

The figure shows the 112x112 crop of each head that goes into the network, the crop of a simulated second
scan with its similarity, and the similarity between the heads. Look at the crops first: they must be
upright with the eyes on one level, otherwise the template points are wrong.

### Privacy: consent, export, delete

The history holds face measurements of people (biometric data), so:

* **Consent.** A new person is only stored once their consent is recorded: `--consent` on `src.ai.report` /
  `src.ai.folder` (today's date is stored), or the yes/no question the window asks the first time a name is
  used. Without it nothing is done and nothing is written. People stored before this rule show "consent: not
  recorded". Consent is a statement typed by the operator; the program cannot check it.
* **Export** everything stored about one person as a CSV file (opens in Excel), for them to take with them:
  `python -m src.ai.history anna --export anna.csv`, or **Export to CSV...** on the History tab. One row per
  comparison; the region volumes and landmark differences are in the last two columns as JSON text. The change
  maps of the time-lapse are point data, not a table, and are not in the CSV.
* **Delete** one person completely: `python -m src.ai.history anna --delete` (type the name again to confirm),
  or **Delete this person...** (a warning first). It removes their rows, their old JSON backup (otherwise a
  rebuilt database would read it in again), their saved change fields, their trend figure and their time-lapse. PDF reports are named after scan files, not
  people, so they are not removed; the program says so and they must be deleted by hand.
* Every PDF report ends with a short **Privacy** section: everything stays on this computer, a language model
  only ever gets the list of computed numbers (checked: no name or file name is in it), and how to export or
  delete a history.

The `consent_date` column was added to the existing database in place (`ALTER TABLE`), so nobody was lost.

### Folder mode: a whole series of visits in one go

```powershell
face3d\Scripts\python.exe -m src.ai.folder data\visits\anna --subject anna --no-llm --consent
```

Or in the window: History tab, type the name, **Add a folder of scans...**. Put all scans of one person in one
folder with the date in each file name (`anna_2026-01-15.ply`; a file without a date gets the date the file was
last changed, and the output says so, because that may be the day it was copied). `src/ai/folder.py` measures
nothing itself; it chains the existing tools: the EARLIEST scan becomes the first scan, its noise floor is
measured if it has none yet (about 20 s, simulated), every later scan is compared with it (its own PDF and one
history entry) and at the end the history table and trend figure are made. A person whose history already uses
another first scan is refused before any work starts. About a minute per scan; the window stops a job after
15 minutes (`config.UI["job_timeout_s"]`), so a folder of more than about 12 scans belongs on the command line.

Found while building it: the report trusted any simulated scan's `.sim.json` (its hidden change), but that truth
only holds against the first scan of the SAME session. In a folder of visits scans from different sessions are
easily mixed, and the report would have claimed a known change that is not there. Now the truth is used only when
the first scan carries the same description; otherwise the scan is still marked simulated, and the report says
that no known truth can be given (test in `tests/test_scan_session.py`).

Run on three simulated visits of HUTUBS pp10 (`data/visits_demo/`, person `folder-demo`, about 3 minutes):
January = a good-scanner scan (the first scan; its floor was measured: 0.36 mm), February = a scan of the same
head from a *typical* scanner (smooth noise) with NO change against January, March = January's own session
partner with the hidden +3 / -2 mm change. March: 2.5 mm outward near the right cheek, 1.6 mm inward near the left
cheek, both correct. February: 0.9 mm out and in, reported ABOVE the noise floor, although nothing changed. That is
the noise sweep's warning showing up in a history: the floor was measured with gentle independent noise, and a
scanner with smooth noise produces two to three times larger false changes. A history is only as good as the noise
floor of the scanner that made ALL its scans, so one person's visits should come from one scanner.
The region volumes make it plain: February's false alarm adds up to 8.4 ml in "rest of the head", spread
thinly over the whole head, while March's real swelling is 1.1 ml in the right cheek. A large volume spread
over the rest of the head is a sign of a floor that is too low, not of a change.

### Time-lapse: the visits one after another

```powershell
face3d\Scripts\python.exe -m src.viewer.timelapse anna        # a stored person
face3d\Scripts\python.exe -m src.viewer.timelapse --demo      # the simulated four-visit demo (~15 s)
```

Or in the window: **Show history** (or folder mode) makes it, **Play time-lapse** opens it in the Windows
image viewer. Output: `results/timelapse_<person>.gif` (one frame per visit, three views, a time line, a fixed
colour scale) and `results/timelapse_<person>.png` (all visits side by side, for a document or a slide); the
demo writes `results/head_mm/m7_timelapse.gif/.png`.

How: each visit's second scan has its own points, so two heatmaps of a person cannot simply be swapped in
place. But every visit is measured against the SAME first scan. When a comparison is saved, its smoothed change
field (the one the numbers come from) is moved onto the first scan's points: each takes the value of the
nearest point of the aligned second scan, and gets none (gray) when that point is more than 5 mm away, which
is a hole or a missing part (`report.field_on_first`). Fields are kept next to the database,
`data/history/fields/<person>/` (numpy files, about 70 KB per visit, plus the first scan's points once, about 400 KB), and
**Delete this person** removes them with the time-lapse. Only the head is drawn: only the head is measured.

- `src/viewer/timelapse.py` frames, GIF and strip; settings in `config.HISTORY` (`timelapse_frame_s`,
  `timelapse_points`, `field_max_gap_mm`)

On the demo history the swelling on the right cheek grows frame by frame (+0.4, +0.8, +1.6, +2.4 mm read;
0, 1, 2, 3 mm added); on `folder-demo` the February frame shows the typical scanner's noise as blotches all
over the face, and March the cheek swelling and dent.

## Milestone 7b: anomaly detector (stretch)

What it does: trains a small autoencoder on what "nothing changed" looks like and compares it honestly with
the simple baseline the rest of the project uses. **Result: the baseline is better. The autoencoder is not
used anywhere else in the pipeline.** `src/ai/anomaly.py` (`PatchGrid`, `AutoEncoder`, `train`, `scores`,
`leave_one_out`), `src/viewer/anomaly_figure.py`; settings in `ANOMALY` in `config.py`.

```powershell
face3d\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # once
face3d\Scripts\python.exe -m src.viewer.anomaly_figure     # results/anomaly/m7_anomaly.png (about 1 min, CPU)
```

How it works:

- **Patch.** A 5x5 "picture" of the signed-distance map around one point of the head, 30 mm across, laid on
  the surface. 4000 patches per scan.
- **Autoencoder.** A network 25 -> 16 -> 4 -> 16 -> 25 that must squeeze a patch through 4 numbers and
  rebuild it. It is trained only on patches of scans where nothing changed (simulated noise, motion and the
  alignment leftover).
- **Score.** How badly a patch is rebuilt. A real change is something the network never saw, so it should
  come back wrong.
- **Baseline.** The strongest value of the smoothed distance map against the noise floor (milestone 3).

Why these choices:

- **Patches of the change map, not of the face shape.** There are three heads; a network of face shape needs
  thousands, and a smooth swelling looks like normal skin. "No change" can be simulated in any amount.
- **Leave one head out.** Each head is judged by a network trained on the other two, so it never saw the
  head it is tested on.
- **Same rule for both alarm limits**: the largest value over the same 20 no-change scans of that head. Both
  methods then look at the same 48 bump scans and 20 new no-change scans.
- **PyTorch, CPU build.** The network has about 1000 weights and trains in seconds; the GPU is not used, so
  it cannot clash with Ollama or the viewer.

Bumps found (of 12 per height), baseline / autoencoder:

| head | 1 mm | 2 mm | 3 mm | 5 mm | false alarms in 20 no-change scans |
|---|---|---|---|---|---|
| `female_head_mm` | 12 / 0 | 12 / 12 | 12 / 12 | 12 / 12 | 2 / 2 |
| `head_mm` | 12 / 0 | 12 / 12 | 12 / 12 | 12 / 12 | 0 / 0 |
| `ten24_head_mm` | 7 / 1 | 11 / 12 | 12 / 12 | 12 / 12 | 0 / 6 |

Which one is better: the baseline. It finds 1 mm bumps the autoencoder misses (31 of 36 against 1 of 36),
they are equal from 2 mm up (one scan apart), and on the coarse `ten24` mesh the autoencoder raised 6 false
alarms in 20 scans against 0. The baseline also tells outward from inward; the autoencoder gives no direction.

A guess at the reason: the autoencoder's score is mostly the noise it cannot rebuild, pixel by pixel, while
the baseline averages 30 vertices and so removes most of that noise before it looks.

**Second experiment (milestone 8): the guess, tested.** The same network was trained and judged on the
SMOOTHED map, exactly what the baseline looks at (`anomaly.smoothed`, the gray bars in the figure). Bumps
found of 12, baseline / autoencoder on the raw map / autoencoder on the smoothed map:

| head | 1 mm | 2 mm | 3 mm | 5 mm | false alarms in 20 |
|---|---|---|---|---|---|
| `female_head_mm` | 12 / 0 / 0 | 12 / 12 / 11 | 12 / 12 / 9 | 12 / 12 / 12 | 2 / 2 / 1 |
| `head_mm` | 12 / 0 / 6 | 12 / 12 / 12 | 12 / 12 / 12 | 12 / 12 / 12 | 0 / 0 / 0 |
| `ten24_head_mm` | 7 / 1 / 0 | 11 / 12 / 10 | 12 / 12 / 11 | 12 / 12 / 10 | 0 / 6 / 0 |

Smoothing helped a little at 1 mm (6 of 36 against 1 of 36, on one head only) and removed the false alarms on
the coarse mesh, but the network then missed 9 of the 108 larger bumps that the raw-map network found all of.
On three heads that looked like noise explaining a small part at best; with 55 more heads (see "Results on
58 heads") smoothing lifted 1 mm detection from 5% to 67%, so noise explains most of it. The baseline (31 of
36 at 1 mm, 107 of 108 above) stays better. Why the smoothed network misses some large bumps was not
investigated.

## Milestone 8: two small classifiers, each against a simple method

Both use one tiny network (`src/ai/classifier.py`, 3-5 numbers in, 8 hidden units; settings in `CLASSIFIER`)
and both are tested by leaving one head out. **Neither is used in the report or the viewer.**

```powershell
face3d\Scripts\python.exe -m src.viewer.quality_learned_figure   # results/quality_learned/m8_quality.png (about 5 min, CPU)
face3d\Scripts\python.exe -m src.viewer.change_type_figure       # results/change_type/m8_change_type.png (under 1 min, CPU)
```

### Learned scan quality checker

What it does: 60 simulated scans per head with random noise (0.1-1.0 mm) and, in half of them, one round hole
(5-60 mm). A scan is truly "usable" when the noise is at most 0.4 mm and no hole is wider than 22 mm. The
network sees three numbers (hole share, largest hole, roughness); the rules are the holes and noise checks of
milestone 5. `src/ai/quality_learned.py`; settings in `QUALITY_LEARNED`.

| head | rules correct | network correct | bad scans called usable (rules / network) |
|---|---|---|---|
| `female_head_mm` | 60 of 60 | 57 of 60 | 0 / 2 |
| `head_mm` | 60 of 60 | 57 of 60 | 0 / 3 |
| `ten24_head_mm` | 54 of 60 | 54 of 60 | 1 / 1 |

Which one is better: the rules (174 of 180 against 168), and they give a reason with every verdict. The
rule-based check stays the one that runs.

### Change-type classifier

What it does: gives a change map one of four descriptive labels: no change, local change (about 40 mm
across), broad change (about 100 mm across), leftover misalignment (the scans are tilted 0.5-1.5 degrees
against each other). 20 simulated scans of each kind per head, changes of 2-5 mm at random places on the
head. Five numbers describe a map (strength, strength of the opposite direction, area, spread, overall
level). The network is compared with a four-line hand rule whose two limits were set from geometry before
any result was seen. `src/ai/change_type.py`; settings in `CHANGE_TYPE`.

| | hand rule | network |
|---|---|---|
| correct, all heads | 208 of 240 | 196 of 240 |
| `female_head_mm` / `head_mm` / `ten24_head_mm` | 62 / 71 / 75 of 80 | 63 / 69 / 64 of 80 |
| no change, labelled right | 47 of 60 | 60 of 60 |
| local change | 55 of 60 | 50 of 60 |
| broad change | 47 of 60 | 28 of 60 |
| leftover misalignment | 59 of 60 | 58 of 60 |

Which one is better: the hand rule overall. Each has one clear weakness. The rule called 13 no-change scans
"misalignment": their strongest value was above a noise floor taken from only 10 scans. The network never
made that mistake but could not tell broad from local (22 broad changes were called local).

The label describes a shape and never a cause: "broad change" is not "swelling".

## More heads: HUTUBS (55 real heads)

The three network comparisons above were judged on three heads. To test them on many more, the
comparisons can add 55 real heads from the **HUTUBS** database (Audio Communication Group, TU Berlin):
3D head meshes made for sound research, free under **CC BY 4.0**. Cite, as its documentation asks:
F. Brinkmann, M. Dinakaran, R. Pelzer, P. Grosche, D. Voss, S. Weinzierl (2019), "A cross-validated
database of measured and simulated HRTFs including 3D head meshes and anthropometric features",
*J. Audio Eng. Soc.*, and the data set: doi [10.14279/depositonce-8487](https://doi.org/10.14279/depositonce-8487).

Getting them (all of it stays in `data/hutubs/`, which git ignores):

1. Download `3D head meshes.zip` (149 MB, MD5 `05987c3bb3574dc4a00aa529764ec404`) from the DepositOnce
   record and unpack it into `data\hutubs\meshes\`.
2. Prepare them (about 12 s each, 11 minutes in all):

```powershell
Get-ChildItem "data\hutubs\meshes\3D head meshes\pp*_3DheadMesh.ply" |
  Where-Object { $_.BaseName -notmatch '^pp(1|88|96)_' } | ForEach-Object {
    $s = $_.BaseName -replace '_3DheadMesh$', ''
    face3d\Scripts\python.exe -m src.core.prepare_mesh $_.FullName --out "data\hutubs\prepared\hutubs_${s}_mm.ply" --units m --up +z --no-figure
  }
```

What the files are, as checked here: 58 PLY files in metres, one closed surface each (head, ears and neck,
cut flat under the neck, no holes), evenly about 1 mm apart, so they were remeshed for the sound
simulation. Up is +z and the face looks along +x in the files; `prepare_mesh` guessed the up axis wrong
(it expects shoulders), so `--up +z` is given. Three files are left out: `pp88` is the same file as `pp22`,
and `pp1` / `pp96` are the same file of a dummy head (FABIAN), not a person. The documentation calls 22/88
"repeated measurements of a human subject", but that was the sound measurement; the mesh is one scan.
After preparing, all 55 face +x, have 1,300 or more vertices in every stable region, and pass the
alignment test (5 checked: 0.06-0.18 degrees, 0.09-0.30 mm). 20 heads are 190-209 mm wide, just over the
130-190 mm sanity range of `prepare_mesh`: ears that stand out, not a unit error (the units are metres).

They are in a subfolder on purpose: the scripts that take every `data\*_mm.ply` by default do not pick
them up. The three comparisons add them with `--hutubs` (our heads are named so a stray copy in `data\`
is not counted twice):

```powershell
face3d\Scripts\python.exe -m src.viewer.anomaly_figure --hutubs data\female_head_mm.ply data\head_mm.ply data\ten24_head_mm.ply
face3d\Scripts\python.exe -m src.viewer.change_type_figure --hutubs data\female_head_mm.ply data\head_mm.ply data\ten24_head_mm.ply
face3d\Scripts\python.exe -m src.viewer.quality_learned_figure --hutubs --scans 20 data\female_head_mm.ply data\head_mm.ply data\ten24_head_mm.ply
```

Results go to `results\anomaly_hutubs\`, `results\change_type_hutubs\` and `results\quality_learned_hutubs\`
(one panel for our heads, one for the HUTUBS heads; per-head numbers in `summary.json`).

Why the anomaly comparison changes with many heads: one network per head would train 58 times on about
4.6 million patches, about a day on the CPU. So the heads are split into 5 groups (each head is still judged
by a network that never saw it) and each network trains on at most 160,000 patches taken evenly from all its
training heads, the amount it had with three heads. With three heads both settings change nothing; the
numbers above were reproduced exactly. The distance maps are kept as float32 to halve the memory.
The quality comparison uses 20 simulated scans per head instead of 60 (1,160 scans, about an hour).

### Results on 58 heads (our 3 + 55 HUTUBS)

Run on 2026-11-18, about 2 hours on the CPU in all. Every scan is still simulated. "Ours" are judged by
networks trained on the 57 other heads, so their numbers differ a little from the three-head tables above.

**Anomaly detector** (bumps found; false alarms in no-change scans), baseline / autoencoder on the raw map /
autoencoder on the smoothed map:

| | 1 mm | 2 mm | 3 mm | 5 mm | false alarms |
|---|---|---|---|---|---|
| ours (3 heads, of 36 per height) | 31 / 1 / 7 | 35 / 36 / 32 | 36 / 36 / 32 | 36 / 36 / 34 | 2 / 9 / 1 of 60 |
| HUTUBS (55 heads, of 660) | 622 / 32 / 440 | 655 / 650 / 643 | 660 / 657 / 653 | 660 / 658 / 657 | 69 / 71 / 57 of 1,100 |

The baseline is still the better method: at 1 mm it finds 94% on HUTUBS against 5% for the raw-map network.
The finding that changed is the second experiment. On three heads smoothing lifted the network from 1 of
36 to 7 of 36 at 1 mm and I wrote that noise "explains a small part at best". On 55 heads smoothing lifts it
from 32 to 440 of 660 (5% to 67%), so the guess that noise swamps the raw-map network was largely right;
three heads were too few to see it. Above 2 mm all three methods find nearly everything. Note the
baseline's own false alarm rate: 69 of 1,100 no-change scans (6%) exceeded a limit set as the largest of 20
earlier scans of that head, so a limit from 20 scans is not a ceiling (as already noted for three heads).

**Change type** (labels right, of 4,640 scans): hand rule 4,355 (94%), network 4,261 (92%). On HUTUBS 4,147
against 4,067 of 4,400; on ours 208 against 194 of 240. The rule is still ahead, by less than before. Each has
its own weakness: the rule labels 102 no-change scans and 152 broad changes "misalignment", the network
labels 144 local changes "broad" and 27 misalignments "no change", but it almost never mistakes a no-change
scan (1,158 of 1,160 right).

**Quality checker** (usable or not, 20 scans per head): rules 1,153 of 1,160 right with 1 bad scan called usable,
network 1,149 with 4. Ours: 59 against 58 of 60; HUTUBS: 1,094 against 1,091 of 1,100. 80% of the HUTUBS
scans are "not usable" by construction, so always answering "not usable" would already score 80%. The rules
are still slightly better and explain themselves.

Limits specific to these runs: the HUTUBS meshes are smooth, closed and remeshed (about 1 mm apart), so
they are kinder than a raw scan; the noise is still the simulated 0.3 mm per point; one seed, nothing tuned.
So "the simple method is as good or better" now holds on 58 heads, but only for simulated scans.

## Noise sweep: what the pipeline can see if the scanner is noisier (milestone 9)

Every result above used one guessed noise: 0.3 mm per point, independent for every point. No real scanner
was measured, so this repeats the bump validation (bumps of 1, 2, 3 and 5 mm at four sites, noise floor
from 20 no-change scans) at several noise levels and for a second kind of noise. `src/viewer/noise_sweep.py`
(settings in `NOISE_SWEEP`, the noise model is `Harness.noise`); about 70 s per head for all 7 levels, CPU only.
`--workers N` measures N heads at once in separate processes (same results: every scan's noise comes from a
fixed seed); all 58 heads with 10 workers took about 10 minutes:

```powershell
face3d\Scripts\python.exe -m src.viewer.noise_sweep --hutubs-sample 55 --workers 10     # 3 own heads + all 55 HUTUBS heads
```

- **Independent noise:** every point has its own noise (the old assumption).
- **Smooth noise:** the same size, but neighbouring points move together (a slow wave over about 6 mm),
  closer to how a real scanner, or a scanner app that smooths its output, behaves. Made by averaging
  independent noise over each point's 30 nearest points and scaling back to the same size.

Result on all 58 heads (head_mm, female_head, ten24_head and the 55 prepared HUTUBS heads; 12 bumps per height
and head, so 696 per height), figure `results/noise_sweep/m9_noise_sweep.png`:

| noise | level (mm) | noise floor (mm) | found at 1 mm | found at 2 mm | found at 3 mm | found at 5 mm | smallest always found | quality check on this noise |
|---|---|---|---|---|---|---|---|---|
| independent | 0.3 | 0.57 (max 1.31) | 95% | 99% | 100% | 100% | 3 mm | PASS |
| independent | 0.6 | 0.81 (max 1.44) | 80% | 99% | 100% | 100% | 5 mm | WARN |
| independent | 1.0 | 1.21 (max 1.99) | 38% | 96% | 100% | 100% | 5 mm | FAIL |
| independent | 1.5 | 1.83 (max 2.77) | 6% | 68% | 96% | 100% | 5 mm | FAIL |
| smooth | 0.3 | 1.21 (max 1.80) | 27% | 94% | 99% | 100% | 5 mm | PASS |
| smooth | 0.6 | 2.18 (max 3.13) | 2% | 33% | 85% | 99% | none up to 5 mm | PASS |
| smooth | 1.0 | 3.56 (max 4.90) | 0% | 4% | 25% | 87% | none up to 5 mm | WARN |

("smallest always found" is the worst head: one head that misses a single bump of a height sets it.)
The first run used 5 heads (the 3 own heads and two HUTUBS heads; kept in `results/noise_sweep_5heads/`) and
read harsher at the higher levels (1 mm bumps at 0.6 mm independent noise: 55% there, 80% on 58 heads) and a
higher ratio between the two kinds of noise (about 3x there). Single heads differ a lot (next list), so 5
heads were too few to pin these numbers down.

What it says:

- **The claim "1 mm changes are found" holds only for low independent noise.** At 0.3 mm independent noise 95%
  of 1 mm bumps are found; at 0.6 mm 80%; at 1.0 mm 38%.
- **Smooth noise is two to three times worse at the same size.** The noise floor with smooth noise is 2.1x the
  floor with independent noise at 0.3 mm, 2.7x at 0.6 mm and 2.9x at 1.0 mm. The change measurement averages
  over 30 points, which removes independent noise (floor about 1.2-1.9 x the noise) but cannot remove noise that
  is the same for all 30 (floor about 3.6-4 x the noise). At 0.3 mm of smooth noise the floor is 1.2 mm and only
  27% of 1 mm bumps and 94% of 2 mm bumps are found.
- **The rule-based quality check cannot see smooth noise.** It measures single-point roughness, so it says
  PASS up to 0.6 mm of smooth noise although the floor is then 2.2 mm. It does warn (and fail) for independent
  noise. A scan that passes the quality check can still have a noise floor several times larger than reported
  if its noise is smooth: the measured floor (button "Measure noise floor", `validation_figure`) uses
  independent noise unless smooth is chosen. The noise-kind check (next section) was added for this: it warns
  when a comparison's noise looks smooth but the floor was measured with independent noise.
- **The floor depends on the head too**: 0.30-1.31 mm on single heads at 0.3 mm independent noise (the highest
  three are HUTUBS heads pp81, pp90 and pp29; the
  maximum over 20 scans is a noisy statistic).

Limits of the sweep: all noise is simulated; "smooth" is one guess (one correlation length, equal to the
averaging patch, which is the least forgiving choice for the method; noise that varies faster behaves like
the independent case, and a wave much longer than the patch is absorbed by the alignment or looks like a
real shape change). Only a measurement on a real scanner (two scans of one person) can say which row applies.
So read the table as a range: if the scanner is this noisy, changes smaller than the floor are not visible.

### Noise-kind detector: is this comparison's noise smooth?

The sweep's warning, turned into a check. Every comparison now gets a quality line **noise kind**: it WARNS when
the change map's noise looks smooth but the noise floor was measured with independent noise, because that floor
is then two to three times too low and noise is reported as change.

```powershell
face3d\Scripts\python.exe -m src.viewer.noise_kind_figure      # both tests + trains the network (about 30 s)
```

- `src/ai/noise_kind.py` the measurement, the hand rule, the simulated scans and the leave-one-head-out test
- `src/ai/quality.py` `check_noise_kind`; `src/viewer/noise_kind_figure.py` `results/noise_kind/m10_noise_kind.png`
- the trained network is saved to `models/noise_kind.pt` (4 KB, git-ignored like every model file). Run the
  command once on a new copy of the project: until then the report uses the hand rule and says so.

How: the change map is averaged over each point's 30 nearest points, as for every number in the report.
Averaging 30 independent values shrinks their spread to 1/√30 ≈ 0.18; smooth noise is already such an average,
so it keeps most of its spread. **Smoothness** = spread after averaging / spread before (robust spreads, so a
real local change barely moves them). The hand rule (smooth above 0.4, halfway between 0.18 and 0.9 on a log
scale) was set before any result was seen. A small network (the same as the other classifiers) also gets the
smoothness after averaging twice and the size of the spread.

| test | hand rule | small network |
|---|---|---|
| 240 harness scans (3 heads, noise 0.1-1 mm, half with a 2-5 mm change), each head judged by a network trained on the other two | 225 | **235** |
| 26 saved scan sessions (own points per scan, noise on both scans, 5 heads incl. HUTUBS), network trained on all 3 heads | 25 | **26** |

**The network is better, so the report uses it.** The rule's mistakes are almost all independent noise below
0.25 mm, where the smooth leftovers of the alignment outweigh the tiny noise (smoothness 0.4-0.75); its one
session miss was a good-scanner session at 0.43. Smooth noise read 0.6-0.8, not the 0.9 guessed beforehand.

What it changes, on folder-demo's visits: January -> February (the false alarm above: a typical-scanner scan with
no change) is now **WARN** ("looks SMOOTH, smoothness 0.58 ... the floor was measured with independent noise");
January -> March and the demo stay PASS. The plain demo reads 0.41: the network calls it independent, the hand
rule alone would warn.

In the window: next to "Person" and "Date", **Noise floor with [independent | smooth] noise** chooses the noise
"Measure noise floor" simulates (its size stays `sensor_noise_mm`, 0.3 mm). After a comparison whose noise-kind check
warned, it switches to smooth by itself and the status line says so: press "Measure noise floor", then compare again.

### How sure: the confidence map

The noise floor is one number for the whole head. The how-sure map says, per point and for the two largest
changes, how much a reading could have come out differently. Optional, because it costs time: about 0.2 s per
re-run on this laptop, 30 re-runs (`CONFIDENCE` in `config.py`).

```powershell
face3d\Scripts\python.exe -m src.ai.report --confidence             # the demo, with a "How sure" section in the PDF
face3d\Scripts\python.exe -m src.ai.confidence                      # the check below, results/confidence/m11_confidence.png
```

In the window: tick **How sure** before "Run comparison"; **Show its map instead of the heatmap** switches the
picture. The sentence appears under "What this says", in "Full text", in the PDF, and Ask can answer "How sure is it?".

How (`src/ai/confidence.py`): the aligned second scan gets a fresh draw of simulated noise (the size and kind the
noise floor was measured with) and a small turn and shift (up to 2 degrees and 2 mm), is aligned again and measured
exactly like the comparison (same 30-point averaging, same head area). Two things make a reading wobble, and both
are in each re-run: where ICP stops, and the scanner's noise. The re-runs' spread `s` is how much one reading
wobbles. **A repeat scan differs from this one by two such wobbles**, so it would likely (9 in 10) read within
reading ± 1.645 × √2 × `s`. Per point the same range gives three classes against the noise floor F: **clearly
changed** (even the low end is beyond F), **within the noise** (the whole range is inside ±F), **possibly changed**
(the range crosses F).

Why the √2, found by testing: the first version gave the re-runs' own 5th-95th percentile. Fresh simulated scans
(same change, own noise and pose) then fell inside only 5 of 10 times outward. That range showed how this scan's
reading wobbles, but left out that this reading is itself one draw. With ± 1.645 × √2 × `s`, 5 comparisons × 20
fresh scans: **96 of 100 outward and 92 of 100 inward readings inside** (about 90 expected), so the ranges are fair
and slightly on the safe side.

On the demo (+3 mm right cheek, -2 mm left, floor 0.62 mm): outward 2.4 mm, a repeat scan likely 2.3-2.5 mm;
inward 1.7 mm, likely 1.5-1.8 mm; clearly changed 0.7% of the head (the two cheek patches), possibly 0.9% (their
rims and a strip at the neck line), the rest within the noise. No re-run failed to align.

## Desktop UI (Tkinter)

```
face3d\Scripts\python.exe -m src.ui.app
```

**Double-click instead:** `launch_ui.bat` starts the window with the project's own Python and no console
window; errors during start-up go to `logs\ui.log` (git ignores it). `make_shortcut.ps1` puts a "Face change
prototype" shortcut on the Desktop (`powershell -ExecutionPolicy Bypass -File make_shortcut.ps1`; run it
again if the project folder moves, the shortcut stores the full path). This is a launcher, not a bundled
`.exe`: it needs the `face3d` environment, `data\` and `models\` where they are, so it works on this
computer only. Bundling everything (Open3D, MediaPipe, PyTorch, the ArcFace model) was considered and left
out: several GB, and the window runs its jobs as `sys.executable -m ...`, which would break inside a bundle.

A window with two tabs, so the tools can be used without typing commands. Tkinter is part of Python:
nothing was installed.

* **Compare two scans**: choose a first and a second scan (leave the second blank for a simulated change,
  or press "Simulated demo"), optionally a person name and the date of the second scan (the result is
  then added to that person's history), and tick whether a language model may write the interpretation.
  The two scan boxes are lists of the prepared heads (`data/` and `data/hutubs/prepared/`); Browse picks any
  other file. The result is a dashboard: a coloured **verdict banner** (green PASS, orange WARN, red FAIL,
  with the reason), three **number cards** (noise floor, largest outward change, largest inward change, each
  with "ABOVE the noise floor", "Within the noise floor" or "No noise floor to judge it"), the **checks as a
  table** (select a row to read its reason), the heatmap, and "What this says" (the interpretation with its
  source: Gemini, local model or template). "Full text" switches to the same result as plain text.
  Click the heatmap to open it full size. "Measure noise floor" measures the first scan's noise floor
  (simulated, about 20 s). "Open PDF report" opens `reports/...pdf`; "Open 3D viewer" starts the Open3D
  window in its own process and says so in the status line if the viewer cannot start (reason from
  `logs/viewer.log`).
* **History of a person**: pick a saved person (or "Simulated demo history") to see the table of
  comparisons and the trend figure. The language-model rewrite of the trend sentence is off by default.

How it works and why: the window does no measuring. Every button runs the same command-line tool
(`src.ai.report`, `src.ai.history`, `src.viewer.demo`) as a separate process and shows what it wrote
(`results/<scan>/summary.json`, the PNG figures). So the UI and the command line cannot disagree, the
window stays responsive during the roughly one-minute comparison, and Open3D rendering stays out of the
Tk process. All buttons are disabled while a job runs (the 4 GB GPU is not shared between the local
model and the viewer). Settings are in `config.UI`. Figure: `results/ui_compare.png`.

Look: the dark navy / violet colours of the presentation (`config.UI["colors"]`), on ttk's "clam" theme because
the Windows theme ignores most colour settings, with a dark Windows title bar where Windows allows it. The verdict
banner keeps the report's green / orange / red; as text on the dark page those are too dark to read, so the checks
table uses lighter versions (`pass_text`, `warn_text`, `fail_text`). The PDF report uses the same navy and violet
but stays white to print: a navy header band, an **At a glance** row (scan quality, noise floor, largest outward and
inward change) before the details, navy table headers with striped rows, and a footer on every page with the
not-a-medical-device notice and the page number.

Tested by driving the real window on prepared heads (our 3, 5 HUTUBS), two different people, the same file
twice, raw and non-mesh files, bad person names and dates. What that found and fixed: a raw, unprepared mesh
(metres, 400,000 triangles) ran for over 6 minutes because Open3D's watertight check alone takes 68 s, so
the scripts now refuse a mesh smaller than 50 mm across with a message ("prepare it first") and skip that
check; a non-mesh file or a bad person name showed a Python traceback; a change was called "within the
noise" when no noise floor existed; the "Open PDF" button opened the previous run's PDF after a failed
run; two different heads failed to line up without saying that the faces look like different people.
A mesh gets no noise floor until one has been measured, so a new head said "no noise floor to judge it":
the **Measure noise floor** button now runs `src.viewer.validation_figure` on the first scan (about 20 s,
simulated scans; the 0.3 mm independent noise of `config.SYNTHETIC`, see the noise sweep for what that
leaves out) and shows the result; the next comparison uses it.
**Simulated scan session** (button, with a choice of scanner): acts out a real visit with simulated scans
from start to report. Three jobs in a row, with a running log and a seconds counter (about 15 s in all):
(1) `src/synthetic/scan_session.py` writes two scan FILES from the head in the first box (blank: the default
head) into `data/sim_scans/` (git-ignored, a new name every time, nothing overwritten): each has its own
points (a random share of the triangles, 55-80%, less on a head that is already coarse; the points are jittered by 0.05 mm first so the two scans pick different ones), its own random head pose and noise of the
scanner's kind, and the second carries a hidden change (+3 mm right cheek, -2 mm left cheek); (2) the noise
floor of scan A is measured with the same noise; (3) the two files go through the normal comparison and PDF,
exactly as two real files would. The hidden change stays hidden at first: the result shows only what the tool
found, and the button **Reveal the hidden truth** then shows the truth next to it, which only a simulation can
do (in a live demo the audience can guess first). "Full text" and the PDF name it at once. The PDF says that both scans are simulated and names the hidden change. The three
scanners are not devices but rows of the noise sweep: *good* = 0.3 mm independent noise, *typical* = 0.3 mm
smooth noise, *poor* = 0.6 mm smooth noise and a 20 mm-radius hole at the chin (`SIM_SESSION` in `config.py`).

**Ask the report.** Under "What this says" a question can be typed about the result on screen ("Where did it
change most?", "Is it above the noise?", "How much volume?"). `src/ai/ask.py` answers only from that comparison's
computed facts (the interpretation's lines plus the region volumes, the quality checks that did not pass, the
alignment residual and whether it is simulated), in three layers:

1. A question about health, causes or what to do (`ask_refuse_words` in `config.REPORT`: doctor, dangerous,
   normal, worry, cause, ...) gets a fixed reply that this prototype only describes shape. No model sees it.
2. Without a language model: the report's own sentences that match the question's words. Always works; anything
   else gets a short help text.
3. The LOCAL model (Ollama) answers from the same facts whenever it runs (the language-model box only decides
   about the PDF summary; with it unticked for a talk, Ask used to give only the report's sentences), and its answer must
   pass the interpretation's checks (every number one of the facts, no diagnosis word, no wrong above/within
   claim), otherwise layer 2 answers and says why. **Never the Gemini API**, even though the interpretation may
   use it: a typed question is free text and could hold a name, and only computed numbers may leave this
   computer.

The hidden change of a simulated session is not among the facts, so a question cannot give away "Reveal the
hidden truth". About 2.6 s per answer without a model (starting the helper program); command line:
`python -m src.ai.ask results\<first>\summary.json "Where did it change most?" [--llm]`.
First real run with `qwen2.5:3b` (folder-demo, January -> March): all answers passed the number check, and two
of them were still wrong in a way no number check sees, so two checks were added. (1) "The change on the cheek
**is real**, as ... 1.6 mm is above the noise floor": above the floor is not "real" (an expression or pose looks
the same, and that scan is simulated), so the prompt forbids it and an affirmative "is/are real/true/genuine" now
discards the answer. (2) "above the noise floor **by 2.5 mm**", where 2.5 mm is the change itself: the report
never computes a margin, so "noise floor by <number>" discards it too. And "Did the nose change?" got "The report
does not say" until every unchanged region became its own fact line ("no change above the noise floor in the
nose"). After that: "The nose did not change above the noise floor."; "The change on the cheek is above the noise
floor."; "How old is this person?" and "Did the chin get bigger?" -> "The report does not say." (the second is
over-cautious: the chin's line is there). A review pass then found more, all fixed: the limit values inside a
warning's reason ("fail above 2.5 mm") counted as numbers the model may use, so the answer's numbers are now
checked against the measurements only; a third real run answered "Is the noise floor normal?" with "no change is
above this value" although both were, so "no change ... above" is discarded when a change is above the floor;
"normal" no longer refuses questions about the measurement ("Is the noise floor normal?"); Enter in the box can no
longer start a second job; Ask always reads the summary of the result on screen; and while the 3D viewer is open it
answers without the language model (4 GB GPU). The first question takes about a minute (the model is loaded from disk),
later ones about 7 s; `llm_timeout_s` is 60 s, so a very slow first load falls back to the report's sentences.
A fourth real run ("What is wrong with this scan?", alignment 1.19 mm against a 1 mm warn limit) needed one
sentence per problem, so an answer may have up to 5 sentences (`ask_max_sentences`; the PDF paragraph keeps its 3),
and it said "1.19 mm, **within the warn threshold**", every number right. A "within/below/under ... threshold/
limit/range/level" sentence is now discarded when it is about a quality check that warned or failed (its name, e.g.
"alignment" or "holes", is in the sentence; a sentence naming no check counts as being about all of them). The limit
values inside a check's reason ("warn above 1 mm", "0.3 for independent noise") are removed from the numbers the
answer may use. The "real", "noise floor by N" and "no change above" checks moved into `report.claim_problem`, so
they now also guard the PDF interpretation and the history trend sentence, not only Ask.

**More questions answered (12-02).** 15 everyday questions on the demo (`head_mm` with "How sure"), local
`qwen2.5:3b`. Before: 13 of 15 from the model, but "What do the colours mean?" and "How does this tool work?" had
no fact to answer from, and answers copied fact lines ("scan quality verdict: pass"). Changes:
- **More facts:** six plain sentences about the method (lining up, the colour map, the 30-point average, what the
  noise floor and the how-sure range are, not a medical device), each region's own peaks, and which checks passed.
- **Only the facts that fit the question:** with every line in the prompt the 3B model said "The report does not
  say" to 9 of 15. It now sees the core facts plus the lines the keyword layer finds for the question (all lines
  only when none match); the number check still accepts every computed number.
- **One retry:** a rejected answer goes back to the model once with the reason; only a second rejection falls back
  to the report's sentences. In the run 3 answers were rescued this way ("2.4 mm ... within the noise floor" ->
  "2.4 mm outward, above the noise floor").
- **Stricter checks, from that run:** every change size in the facts is judged against the floor (region peaks and
  how-sure ranges too: "the left cheek moved outward by 0.3 mm ... above the noise floor" passed before); an explicit
  "<value> mm is within/above the noise floor" is judged even when the sentence also uses the other word ("the 1.7 mm
  value is within the noise floor, so it cannot be trusted as a change above noise"); "the result/change is within
  the noise floor" without a number is discarded when both largest changes are above it; "is considered a real
  change" now counts as calling it real.
- **Ask no longer depends on the language-model box** (see layer 3).

After: 12 of 15 from the model, in plain sentences (colours, how it works, what the noise floor means, "Can I trust
the 1.7 mm value?" all answered correctly); the 3 it could not get right twice ("How sure is the result?", "What
changed on the left side?", "Is this a real person?") fell back to the report's sentences instead of a wrong
answer. Before these changes 2 of those 3 had passed with a wrong claim. Still possible: vague or
loosely reasoned sentences without a number (the alignment residual "within the noise floor of 0.6 mm" compares two
different things; "the scan quality is good, as the largest change is 2.4 mm"). A 3B model is the limit of a 4 GB GPU.

Limits: the keyword layer matches words, it does not understand the question, so an unusual wording gets the
help text or more lines than needed. The checks on the model catch wrong numbers and five kinds of wrong claim
(above/within the noise floor, "real", a margin above the floor, "no change above" when one is, "within a limit"
of a check that warned); each was added after a real answer got through, and a wrong place or a wrong order still
passes, so the source line under every answer says which layer answered.

Batch check of the whole chain (27 sessions: 3 heads, `head_mm`, `female_head`, `hutubs_pp10`, times 3 sessions
per scanner, floor measured per session; no alignment failed). "At the right place" = the finding names the
cheek that really carries the change:

| scanner | quality verdicts | noise floor (mean) | outward, truth +3 mm: reading, above the floor, at the right place | inward, truth -2 mm: reading, above, at the right place | above the floor but at the WRONG place |
|---|---|---|---|---|---|
| good | 9 pass | 0.66 mm | 2.4 mm, 9 of 9, 9 of 9 | 1.4 mm, 9 of 9, 9 of 9 | 0 |
| typical | 9 pass | 1.34 mm | 2.5 mm, 9 of 9, 9 of 9 | 1.6 mm, 6 of 9, 7 of 9 | 1 |
| poor | 9 warn (the hole) | 2.38 mm | 2.7 mm, 7 of 9, 7 of 9 | 2.4 mm, 3 of 9, 4 of 9 | 5 (2 outward, 3 inward) |

What it says: with the good scanner both changes are found where they are, reading about 80% (3 mm) and 70%
(2 mm) of their true size, the known smoothing effect. With smooth noise (typical) the smaller change is missed
or misplaced in about a third of the sessions. With the poor scanner the quality check rightly warns, the floor
is above both changes' readings in most sessions, and **5 of the 10 findings that stood above the floor were at
the wrong place**: with a noisy scanner the tool can report a change above its own noise floor that is not the
real one, and only the revealed truth shows it. That is the reason for the feature. Three sessions per cell is a
small sample; read the counts as an indication.

A bug found by this batch and fixed: thinning each scan to 55-80% of the triangles gave a "good scanner" a
point-density WARN on `female_head` (already 2.8 mm between points, 3.3 mm after thinning); the share is now
limited so that the spacing stays under the warning line, and the points are jittered by 0.05 mm before the
thinning so that the two scans still pick different points on a coarse head. Another: the PDF said the noise
floor was measured with the session's noise even when the floor on file came from the "Measure noise floor"
button (default noise); it now reports the noise the floor was really measured with.

Limits of the session: everything comes from ONE head, both scans are
of the same surface (no expression, hair or lighting), the noise models are assumptions, and the floor
measurement treats scan A as clean, so it under-states the difference of two noisy scans by up to about 1.4 times
(see the docstring of `scan_session.py`). It shows how the method behaves, never how a real scanner does.

Checked by hand with real runs (not automated tests, so they are described here):

- **The language-model chain with a session** (window default: checkbox on): Gemini (`gemini-3.5-flash-lite`,
  numbers only) wrote an accepted paragraph for one session; for another its text was discarded by the claim
  check. With the key removed, Ollama (`qwen2.5:3b`) answered and was also discarded once (it called 2.53 mm
  "within" a 2.51 mm floor); with Ollama unreachable too, the template was used. Each fall-back says why in the
  report note. The small model is not good at judging two close numbers, which is exactly what the claim check
  is for. Found and fixed: a change of 2.54 mm and a floor of 2.47 mm both printed as "2.5 mm", so the fallback
  sentence read "2.5 mm, above the noise floor of 2.5 mm"; `src/ai/numbers.py` now prints two decimals
  whenever a change and the floor would otherwise look equal (report, PDF, facts for the model, window).
- **The viewer keys 1/2/3**, with real key presses sent to the Open3D window and its screenshots measured: key 2
  and 3 switch to the plain scans (coloured share 0.217 -> 0.001), key 1 returns to a picture with the same pixel
  count as at the start (so the camera does not move), and the yellow and green markers stay on.
- **Launching** `launch_ui.bat` from another folder with no Python on the PATH and no `PYTHONPATH`: the window
  opens and the log is empty; from a folder without `face3d` it writes its message to `logs\ui.log` and opens it.
  A real reboot was not tested.

The "Open 3D viewer" button used to say "started" even when the viewer exited at once (two different heads);
it now reports the reason.

Look (second pass, checked with screenshots at 125% display scaling): the window is now DPI-aware (before,
Windows enlarged it as a picture, so every letter was slightly blurry), uses Segoe UI, and fits itself to
the screen. The first dashboard hung the layout: a label that wraps to its container's width must not also
request that width, or the layout never settles (caught by the window test); wrapping labels request one
character and stretch instead. Heatmaps are resized with Pillow (LANCZOS, white margins trimmed) instead of
shrunk by a whole number (a 1690 px figure used to come out 422 px wide and unreadable). The icon is drawn
by `src/ui/icon.py` (`python -m src.ui.icon` writes `src/ui/icon.ico`, which `make_shortcut.ps1` uses).

Limits: Windows only for "Open PDF" (`os.startfile`) and for the DPI call; a comparison takes about a minute
and cannot be cancelled (it stops after `config.UI["job_timeout_s"]`); small text inside the heatmap is
still small at this size, click it to open it full size; the window shows what the CLI wrote, so a failed
run shows only the last lines of its error output; the result area is not scrollable, so on a screen under
about 900 pixels high the bottom (the "why" line of the checks) can be cut off. The window itself is a thin
shell: it is covered by tests of its helpers, of the dashboard and image widgets and a smoke test of the
button states, not by click-by-click tests.

## Presentation (16 slides, about 11 minutes)

A dark navy/violet/pink deck for a non-expert audience. Two scripts make it, in this order:

1. `presentation/make_assets.py` draws the pictures into `presentation/assets/`: slide backgrounds, four step icons,
   head renders (points, wire mesh, shaded surface, stable regions, before/after alignment) from the working mesh with
   Open3D offscreen, an explainer of the noise floor, and crops of the HUTUBS heatmap and of the demo window. Two
   pictures are screenshots you take once (`results/hutubs_pp10_mm/` heatmap, a scan-session window saved as
   `assets/viewer_raw.png`); without them the script skips those pictures.
   The app slides (12 and 14) use three more pictures made by hand once and then cropped by the script: a screenshot of
   the desktop window after "Simulated scan session" (`assets/session_good.png`), page 1 of a simulated report PDF
   rendered to an image (`assets/report_raw.png`, with the Windows PDF API from PowerShell), and the simulated demo
   history chart (`python -m src.ai.history --demo --mesh data\hutubs\prepared\hutubs_pp10_mm.ply`, which writes
   `results/hutubs_pp10_mm/m7_history.png`). The window screenshot's status lines are cut off because they show a
   Windows user name in a file path.
2. `presentation/make_motion.py` renders the moving heads as looping GIFs (`spin_*.gif`: the head swaying left and
   right, `align_move.gif`: the second scan sliding onto the first). Same command with `make_motion.py`.
3. `presentation/build_deck.js` builds `presentation/face_scan.pptx` with the npm package `pptxgenjs` (installed in
   `presentation/`; `npm install` there once). The slide text and speaker notes are in the script; the charts read
   their numbers from `results/*/summary.json`, so they follow the project.

```powershell
$env:PYTHONPATH = "."; face3d\Scripts\python.exe presentation\make_assets.py
cd presentation
$env:NODE_PATH = "$PWD
ode_modules"; $env:PPTX_SKILL_DIR = "<folder of the pptx skill>"; node build_deck.js
```

Motion: every slide has a transition (fade, a push where a new part starts on slides 4, 9 and 12, a slow fade at the
end), and the cards, pictures and charts appear one after another on their own, a moment after the slide opens, so no
extra clicks are needed while talking (the three charts are animated the way PowerPoint's "By Category" and "By Series" options do it: axes first, then bars grow one bump height or one task at a time, and each line is drawn left to right, one after the other). pptxgenjs cannot
write transitions or animations, so `presentation/motion.js` adds them to the finished file by editing the slide XML.
The background moves too, in three depths that never move in step (each is an out-and-back loop of 4.5 to 14 s, eased at both
ends, repeating until the slide ends): three big soft colour glows (`orb_*.png`, no edge) float along curved paths and are
fainter on content slides so text stays readable; the dot field drifts about 1 % of the slide and is drawn 60 px beyond
every edge so no border shows; the rings stay in place and fade to half strength and back. A slide background cannot move,
so `make_assets.py` writes the layers (`bg_*` gradient for the layout, `dots_*`, `rings_*`, `orb_*`, `backdrop.json`) and
`build_deck.js` (`GLOWS`) puts them at the back of every slide; `motion.js` animates them and also merges identical
pictures, because pptxgenjs stores the same picture again on every slide. PowerPoint called the file corrupt when a motion
path had `ptsTypes` or `rCtr`, so they are left out. A first version (rings scaling, dots sliding as one block) looked
crude: the ring spacing wobbled and the dot block showed a border.
The GIFs only move in slide-show mode (F5); the exported slide images show their first frame. To write to another
file name (PowerPoint locks a file that is open), set `$env:DECK_OUT = "face_scan_motion.pptx"` before `node build_deck.js`.

The build script also needs the pptx skill's `apply_theme.js` (it writes the colour theme into the file). The deck was
checked by opening it in PowerPoint through its automation interface and exporting every slide as an image. Generated
files (`assets/`, `render/`, `node_modules/`, `*.pptx`) are git-ignored because they show faces. Known limits of the deck:
the heading font Bahnschrift SemiBold ships with Windows, so another computer substitutes a font and text may wrap
differently; a rebuild overwrites hand edits made in PowerPoint; `npm audit` reports 2 high advisories in
`image-size`, which pptxgenjs uses to read picture sizes (it only reads our own PNGs, and the suggested fix is a
breaking version change, so it was left alone). The noise explainer on slide 7 is drawn for explanation, not measured.

## Known limits (for the report)

- **The milestone 8 comparisons are one setup each on simulated scans** of three heads, and again of 58
  (see "Results on 58 heads"). One network size, one seed, nothing tuned. "The simple method is as good or
  better" holds for these setups only, and never on a real scanner's noise.
- **The learned quality check is partly circular.** Its truth (0.4 mm noise, 22 mm hole) follows the same
  reasoning the rules' limits came from, so the rules are judged against their own homework. About 4 of 5
  simulated scans were "not usable", so always answering "not usable" would already score about 79%. Only
  holes and noise were simulated; the point-density rule was left out of the comparison.
- **The change-type classes are exactly the four things that were simulated.** A real change that is none of
  them (two changes at once, a different expression, hair) still gets one of the four labels. Changes
  started at 2 mm.
- **The checks on LLM text catch wrong numbers and one kind of wrong claim, nothing else.** A sentence with
  the right numbers and a wrong statement passed in the trend paragraph's first real run (see milestone 7a).
  Since then a text is also discarded when a sentence says only "above" about a value that is within the
  noise floor, or the reverse (`false_claim` in `src/ai/report.py`, used by the report and the trend
  paragraph). That check is blunt: it cannot judge a sentence that uses both words, and it sees no wrong
  place, order or wording. The fixed sentences are the reliable layer. The largest change of each scan in a
  history may sit at a different place; only the place of the latest scan is named.
- **The noise rule was calibrated on two dense meshes and reads the coarse one differently.** On
  `ten24_head_mm` (3.9 mm point spacing) the clean roughness is 0.14 mm, not 0.04-0.06, and roughness grows
  by about 0.87 x the noise, not 0.74. So the rule warns from about 0.35 mm of noise instead of 0.4 mm; this
  explains 5 of the rules' 6 wrong verdicts on that head in the learned-checker comparison. The sixth was a
  47 mm hole that merged with the open edge of the scan and was seen by neither method.

- **The anomaly comparison is one configuration on simulated scans.** One patch size, one network size, one
  random seed, three heads, round bumps, independent noise per vertex. The network was not tuned to try to
  win, so "the baseline is better" holds for this setup and is not a general statement about autoencoders.
  The baseline has to get the direction of the change right and the autoencoder does not, which if anything
  favours the autoencoder.
- **A noise floor from 20 scans is not a ceiling.** On `female_head_mm` both methods raised 2 false alarms in
  20 fresh no-change scans: about 1 scan in 10 exceeded a limit set as the largest of 20 earlier ones.
- **The identity check is weak evidence.** ArcFace was trained on photos; the renders have no skin texture,
  eyes or hair. Different heads score up to 0.55 here, where different people in photos usually score below
  about 0.3, so untextured faces look much more alike to it. The "same person" pairs are the same mesh with
  simulated noise, which is optimistic: a real second scan will score lower, and how much lower is unknown.
  The threshold comes from three heads only. The subject name in the history is still whatever was typed.
- **Face recognition is biometric identification**, more sensitive than measuring shape. It runs locally and
  stores one similarity number per comparison, never the embedding.
- **Landmark lines in the history can look like trends from jitter alone.** In the demo nothing near the
  mouth or nose was changed, yet mouth width and nose tip projection each drifted by about 2-3 mm across the
  four visits. Read them against the landmark jitter, not by eye.
- **The history demo is simulated** and its dates are made up. No real series of scans exists yet.
- **The how-sure ranges are only as right as the simulated noise.** They come from re-running the comparison
  with fresh SIMULATED noise of the size and kind the floor was measured with; a real scanner whose noise is
  larger or differently shaped gives a wider real spread than the range says. The first scan's own noise, pose
  and expression are not in it. Checked on one head, one simulated change and independent noise only (96 and 92
  of 100 inside a 9-in-10 range); with smooth noise the coverage was not measured. It assumes the readings
  wobble evenly (a normal spread).
- **The noise-kind check knows two simulated noise models only.** Smooth noise is simulated as independent
  noise averaged over the 30-point patch; a real scanner's noise may be smooth over a shorter or longer
  distance, which would read in between. The map holds the noise of both scans and any leftover misalignment.
  It warns about the floor; it does not correct it (measure the floor again with `--noise-kind smooth`). The
  network was trained and tested on simulated scans of 3 heads (plus sessions from 5); the hand rule decides
  when the network file is missing, and it would warn on the plain demo (0.41 against its 0.4).
- **The time-lapse shows only comparisons saved since it exists.** Older entries have no field and are left
  out (the output says how many). Each value is copied from the NEAREST point of the second scan, which is
  fine for scans of similar density; a much coarser second scan would show its point pattern. The GIF has 256
  colours, so the colour scale is drawn in steps.

- **The viewer window has no color bar and no text.** Open3D's simple window cannot draw them; the legend
  and the numbers are printed in the console. The marker balls (4 mm radius) hide the centre of the patch
  they mark; press `3` to see the surface without colors. Key switching was not covered by a test (it needs
  a window and a key press).

- **The report reads change sizes low.** The size of a change is the average over the 30 nearest points (a
  patch about 15 mm across), because the noise floor was measured that way and only like can be compared with
  like. A 3 mm swelling 40 mm wide reads 2.4-2.5 mm; smaller, sharper changes read lower still.
- **Volumes read low, and differently per head.** Only the change above the noise floor is counted, so the
  rim of a change is lost: 74-97% of a 3 mm swelling's volume on the two heads, 22-63% of a 1 mm one. Regions
  are cut by straight-line distance to five points, not by anatomy (the nose region reaches the eyes), and a
  change on a border is split between two regions. Tested with one bump shape at one place.
- **Quality thresholds are starting values**, tuned on two computer models with simulated noise. The noise
  rule cannot see noise a scanner app has already smoothed away, and it reads real fine detail (hair, beard)
  as noise. A single hole wider than 95 mm in an otherwise closed mesh is mistaken for the scan's edge.
- **The local language model was not run for the results above** (`--no-llm`); layer 2 is tested with a fake
  model only. `qwen2.5:3b` was run once since (on `ten24_head_mm.ply`) and its text passed the number check;
  one run says nothing about how often it passes.
- **Landmark differences in the report are judged against twice the single-scan jitter** (both scans can be
  off at once). In the demo the mouth width differed by 3.2 mm although the mouth was not changed.
- **Distance is to the NEAREST surface point**, not along a fixed direction. It
  underestimates change on steep slopes and sideways (tangential) shifts, and the
  sign can flicker at sharp edges, folds and open boundaries.
- **Alignment residual looks like change.** A smooth +-0.5 mm pattern appears on
  the neck/shoulders even for an exact copy, because small rotation errors grow
  with distance from the fitted regions. In the no-change test the mean |d| was
  0.17 mm, p95 0.43, max 0.6 mm. That is an optimistic, preliminary noise floor
  (same mesh, no sensor noise); the real one comes from milestone 3. Changes
  below it must not be reported as real.
- **Left/right naming assumes an un-mirrored mesh** (Y up, face along +Z gives
  +X = subject's left). A mirrored scan source swaps the names `left_ear_area` /
  `right_ear_area` in `config.py` and the "left/right" wording in figures.
- **The figure is a simulated change**, not a real patient comparison.

- **Mesh scale of `head_mm.ply` is an estimate.** It looked about half of real head size
  (81 mm wide, 100 mm deep); `MESH_SCALES["head_mm.ply"] = 1.9` in `config.py` is a guess from
  typical adult proportions. Absolute millimeter values are only as reliable as that
  number until it is replaced by a measured distance. Relative comparisons between
  two scans of the same file type are not affected.
- **Alignment residual (`rmse_mm`)** is measured on the exact stable regions at full
  resolution (about 0.2 mm for an exact copy, which includes ~0.2 mm of mesh-sampling
  discretization). Open3D's own RMSE (`icp_inlier_rmse_mm`) reads ~1.5 mm for the
  same case because of the source-selection margin, so do not use it for quality
  verdicts.
- **Orientation detection is a heuristic.** Up: shoulders are bigger than the head on
  either side of the neck (confidence only 1.2 on `female_head`, correct but weakly
  supported). Face: the axis whose + and - sides differ most (nose has no twin at the
  back, ears come in pairs), then the more protruding side. Checked by eye on two
  busts (`head_mm`, `female_head`). Meshes without shoulders, lying down, or with
  hats/hair buns/large beards are untested; use `--up` / `--face` then.
- **Unit guessing** without a file header is only a guess from the size (inches look
  like centimeters). Pass `--units` when you know them.
- **Stable regions were tuned by eye on `head_mm.ply`.** They are fractions of a cranium
  box; the crop height is now found per mesh (the neck), which reproduces the tuned
  value on `head_mm.ply` (0.593 vs 0.59) and worked on `female_head`, but the
  fractions themselves may need adjusting for very different head shapes.
  The "ear" boxes cover the side of the head at ear level, not the ear itself.
- **The start guess assumes prepared meshes and a moderate rotation.** It moves the top of the head
  onto the target's and rotates nothing, so both scans must come from `prepare_mesh` (same axes) and
  start within ICP's reach (tested to 20 degrees and a 50% difference in crop, on both meshes, with
  the same head cropped, not two real scans). The earlier PCA start was 173 degrees off at a 40%
  crop difference. Beyond ICP's reach the program raises "alignment failed" (residual above
  `QUALITY` fail or fitness below `ICP min_fitness`); a feature-based start would be the upgrade.
- **Lever arm.** Alignment is fitted on the head. Error grows with distance from the
  fitted regions (about 0.1 degrees of rotation error is 0.5 mm at 300 mm).
- **The tests move one mesh against itself.** Real repeat scans add sampling
  differences, expression changes and hair, so real accuracy will be worse than the
  numbers above. The simulated noise floor is in milestone 3; a real one needs repeat scans.
- Only a face profile exists; no arm/leg support.
- **Validation is optimistic.** Noise is independent Gaussian per vertex (0.3 mm, an
  assumption: the capture hardware is undecided) and the motion is a rigid turn/shift;
  real scanners add correlated noise, expression changes, hair and holes. The same mesh is
  both reference and base of the later scan, so there is no re-sampling difference.
  Real results will be worse; the 100% detection says the geometry works, not that
  real 1 mm changes will be found.
- **Smallest size tested is 1 mm**, only 1.6-1.9x above the noise floor (0.62 and 0.54 mm). Nothing
  below 1 mm was tried, and 12 scans per size is a small sample. The noise floor is a maximum over
  20 repeats: steadier than 5 (which had understated it, 0.44 instead of 0.62 mm on `head_mm`),
  but still an estimate of a tail.
- **Reading accuracy.** Cheeks and chin read within about 5-10% of the true size (0.95-1.10 of it;
  the small positive bias on `female_head` comes from picking the strongest of many noisy points).
  The top-of-head site reads low, 91-92%: distance is measured to the nearest point, not along the
  bump direction, which reads low on curved surfaces, and this site is an alignment area, so any
  pull of the change on the alignment is mixed in; the test cannot separate the two.
- **The evaluated area is the head plus a strip below the neck line** (`eval_below_neck_fraction`),
  not the shoulders. Smoothing uses the 30 nearest vertices; a fixed radius gave a false noise
  floor of ~1.2 mm on sparse parts of the mesh (extreme value of unaveraged noise).
- **Bump places are chosen from proportions and the face profile**, snapped to the surface. The chin
  is found from the under-chin edge: going down the mid-line below the nose, the front-most surface
  falls back toward the neck by more than 0.12 x head depth within 10 mm; the site is 0.10 x head
  depth above that edge (the middle of the chin pad). A first version picked the lowest bump of the
  profile and landed on the lips of `female_head`; the edge method fixed that. It is checked by eye
  on two meshes, and by tests on variants of them (scaled, thinned to 8k triangles, noisy, tilted
  8 degrees, cut off under the chin: all within 0-8 mm). It is not guaranteed for every model: when
  no edge is found the site is a proportion-based guess, and the figure then prints a red NOTE.
  Panel 1 of the figure shows front and side view with the sites, so a wrong site is easy to spot.
- **Landmarks under-state real change.** With no noise, widening both mouth corners by a known amount
  was followed by only about a fifth to a half of it (20% on average over 2-8 mm); the model pulls its
  guess toward a typical face. Landmark distances therefore describe shape and must differ by more than
  their jitter to count; the surface heatmap stays the main tool for change.
- **Landmark jitter is simulated.** Noise is independent per vertex and the same mesh is both scans, so
  real scans will jitter more; the usable flags (jitter at most 3 mm, a TUNE value) hold for the simulated
  noise only. The nose-tip-to-chin distance is not usable on either test head (the chin landmark flips
  between chin and neck on the bearded `head_mm`; 4.0 mm on `female_head`).
- **The detector is not guaranteed on other meshes.** It was trained on photos and worked on two untextured
  renders with closed eyes; when it finds no face the code raises `LandmarkError` instead of guessing.
  About 5% of noisy renders lost the face even with light retries. A head turned far from frontal is untested.
- **Scale hint, not proof.** `female_head` (real mm) gives adult-sized distances (outer eye corners 87.5 mm),
  and `head_mm` at the estimated scale 1.9 gives distances about 20% smaller (70.5 mm). That is consistent with
  its scale being underestimated, but two heads cannot prove it.
