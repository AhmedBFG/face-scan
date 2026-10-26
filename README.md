# Face Scan: 3D facial change detection prototype

Student prototype that compares two 3D face scans of the same person taken at
different times and shows localized structural change. **It is a non-clinical
visualization and tracking tool, not a medical measurement device.**

All code uses millimeters and the project venv (`face3d`, Python 3.11).

## Status

| Milestone | State |
|---|---|
| 1. ICP alignment on stable regions | done (see below) |
| 2. Signed-distance heatmap | done (see below) |
| 3. Synthetic validation harness | todo |
| 4-7. Landmarks, AI report, viewer, stretch | todo |

## Milestone 1: ICP alignment

What it does: aligns scan A onto scan B using only regions that should not change
(upper forehead/skull and the ear-level sides of the head), so real change is not
absorbed by the alignment.

- `src/core/mesh_io.py` load, clean and describe meshes (`load_mesh`, `clean_mesh`, `mesh_stats`)
- `src/core/orientation.py` finds which way the face looks (nose-tip test)
- `src/core/alignment.py` coarse PCA start, stable-region selection, point-to-plane ICP
- `config.py` every path and threshold (`ICP`, `PROFILES["face"]`, `MESH_SCALES`, `FACE_AXIS`, `PREPARE`)

Run the tests and the figure from the repo root:

```powershell
face3d\Scripts\python.exe -m pytest
face3d\Scripts\python.exe -m src.viewer.alignment_figure [mesh]   # results/<mesh name>/m1_alignment.png
```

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
face3d\Scripts\python.exe -m src.viewer.alignment_figure data\emale_head_mm.ply
face3d\Scripts\python.exe -m src.viewer.heatmap_figure   data\emale_head_mm.ply
face3d\Scripts\python.exe -m src.viewer.compare_meshes                  # one table, all meshes
face3d\Scripts\python.exe -m src.viewer.compare_meshes --csv results\comparison.csv
```

The two figures are written for readers who know nothing about the project (they can
be shown as they are): numbered steps, plain words instead of jargon, a scale bar
instead of axis numbers, and a text box saying what you are looking at. The alignment
figure shows start, parts used, result and the leftover gap; the heatmap figure
labels the added and the found change directly on the face, shows the share of the
surface that changed, and explains the colours. Drawing helpers shared by both are in
`src/viewer/plotting.py`; change the wording there and in the two `run()` functions.

The heatmap demo places its simulated +3 mm bump and -2 mm dent from the head's own
proportions (not fixed millimeter offsets), so it works on heads of any size. All
numbers in the comparison come from simulated changes on each mesh itself: they show
how the pipeline behaves on different meshes, not accuracy on real scans.

## Mesh viewer

Quick interactive look at a mesh (`src/viewer/view_mesh.py`, Open3D window; not the
final demo viewer of milestone 6).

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

## Known limits (for the report)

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
- **Vertex spacing vs quality thresholds.** `QUALITY` expects 0.3-2.0 mm spacing, but
  the scaled `head_mm.ply` has about 2.3 mm and `female_head` 2.8 mm. The thresholds
  need re-tuning in milestone 5 (or the meshes need to be denser).
- **Stable regions were tuned by eye on `head_mm.ply`.** They are fractions of a cranium
  box; the crop height is now found per mesh (the neck), which reproduces the tuned
  value on `head_mm.ply` (0.593 vs 0.59) and worked on `female_head`, but the
  fractions themselves may need adjusting for very different head shapes.
  The "ear" boxes cover the side of the head at ear level, not the ear itself.
- **Coarse start assumes similar crop and pose.** PCA + centroid only works when both
  scans cover the same area and differ by a moderate rotation. Large pose changes
  or very different crops need a different start (e.g. feature-based).
- **Lever arm.** Alignment is fitted on the head. Error grows with distance from the
  fitted regions (about 0.1 degrees of rotation error is 0.5 mm at 300 mm).
- **The tests move one mesh against itself.** Real repeat scans add sampling
  differences, expression changes and hair, so real accuracy will be worse than the
  numbers above. The noise floor will be measured in milestone 3.
- Only a face profile exists; no arm/leg support.
