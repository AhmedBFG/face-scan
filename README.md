# Face Scan: 3D facial change detection prototype

Student prototype that compares two 3D face scans of the same person taken at
different times and shows localized structural change. **It is a non-clinical
visualization and tracking tool, not a medical measurement device.**

All code uses millimeters and the project venv (`face3d`, Python 3.11).

## Status

| Milestone | State |
|---|---|
| 1. ICP alignment on stable regions | done (see below) |
| 2. Signed-distance heatmap | todo |
| 3. Synthetic validation harness | todo |
| 4-7. Landmarks, AI report, viewer, stretch | todo |

## Milestone 1: ICP alignment

What it does: aligns scan A onto scan B using only regions that should not change
(upper forehead/skull and the ear-level sides of the head), so real change is not
absorbed by the alignment.

- `src/core/mesh_io.py` load, clean and describe meshes (`load_mesh`, `clean_mesh`, `mesh_stats`)
- `src/core/orientation.py` finds which way the face looks (nose-tip test)
- `src/core/alignment.py` coarse PCA start, stable-region selection, point-to-plane ICP
- `config.py` every path and threshold (`ICP`, `PROFILES["face"]`, `MESH_SCALE`, `FACE_AXIS`)

Run the tests and the figure from the repo root:

```powershell
face3d\Scripts\python.exe -m pytest
face3d\Scripts\python.exe -m src.viewer.alignment_figure   # writes results/m1_alignment.png
```

Tests recover known rotations (up to 15 degrees) and shifts (up to 15 mm) within
0.5 degrees / 0.5 mm, also with 0.3 mm noise and with a 5 mm bump outside the
stable regions.

## Known limits (for the report)

- **Mesh scale is an estimate.** `head_mm.ply` looked about half of real head size
  (81 mm wide, 100 mm deep); `MESH_SCALE = 1.9` in `config.py` is a guess from
  typical adult proportions. Absolute millimeter values are only as reliable as that
  number until it is replaced by a measured distance. Relative comparisons between
  two scans of the same file type are not affected.
- **Face direction is a heuristic** (most protruding point on the mid-line). It was
  confirmed by eye on one bust (`results/m1_alignment.png`). Other scans, or heads
  with large hair/hats/beards, are untested.
- **Stable regions were tuned by eye on one mesh.** They are fractions of a cranium
  box obtained by cropping the bust at the chin; different framings need a new crop.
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
