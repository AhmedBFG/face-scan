"""Print one table comparing every mesh that has a results/<mesh>/summary.json.

    face3d\\Scripts\\python.exe -m src.viewer.compare_meshes
    face3d\\Scripts\\python.exe -m src.viewer.compare_meshes --csv results\\comparison.csv

Fill the summaries first with the figure scripts (one run per mesh):
    ... -m src.viewer.alignment_figure data\\a_mm.ply
    ... -m src.viewer.heatmap_figure   data\\a_mm.ply
A mesh missing one of the two runs simply shows '-' in those columns.
Every number comes from simulated changes on that mesh itself, so it compares how
the pipeline behaves on different meshes, not how accurate it is on real scans.
"""

import argparse
import csv
import json

import config
from src.viewer.heatmap_figure import BUMP_MM, DENT_MM

# (column title, section, key path, format)
COLUMNS = [
    ("mesh", "mesh", ("file",), "{}"),
    ("triangles", "mesh", ("n_triangles",), "{:d}"),
    ("spacing mm", "mesh", ("vertex_spacing_mm",), "{:.2f}"),
    ("scale", "mesh", ("scale_applied",), "{:g}"),
    ("rot err deg", "alignment", ("rotation_error_deg",), "{:.3f}"),
    ("pt err mm", "alignment", ("point_error_mm",), "{:.3f}"),
    ("align rmse mm", "alignment", ("rmse_mm",), "{:.3f}"),
    (f"bump {BUMP_MM:.1f} ->", "heatmap", ("bump_measured_mm",), "{:+.2f}"),
    (f"dent {DENT_MM:.1f} ->", "heatmap", ("dent_measured_mm",), "{:+.2f}"),
    ("background |d|", "heatmap", ("background_mean_abs_mm",), "{:.3f}"),
    ("p95 |d|", "heatmap", ("stats", "p95_abs_mm"), "{:.3f}"),
    ("noise floor mm", "validation", ("noise_floor_mm",), "{:.2f}"),
    ("smallest found mm", "validation", ("smallest_height_always_found_mm",), "{:g}"),
    ("size err mm", "validation", ("overall", "size_error_mean_mm"), "{:+.2f}"),
    ("position err mm", "validation", ("overall", "location_error_mean_mm"), "{:.1f}"),
    ("landmarks usable", "landmarks", ("n_usable",), "{:d}"),
    ("worst landmark jitter mm", "landmarks", ("worst_noise_mm",), "{:.1f}"),
]


def _get(summary, section, path):
    node = summary.get(section)
    for k in path:
        if not isinstance(node, dict) or k not in node:
            return None
        node = node[k]
    return node


def collect():
    rows = []
    for f in sorted(config.RESULTS_DIR.glob("*/summary.json")):
        s = json.loads(f.read_text())
        rows.append([_get(s, sec, path) for _, sec, path, _ in COLUMNS])
    return rows


def main():
    ap = argparse.ArgumentParser(description="Compare per-mesh results.")
    ap.add_argument("--csv", help="also write the table to this CSV file")
    args = ap.parse_args()
    rows = collect()
    if not rows:
        raise SystemExit("no results/<mesh>/summary.json found; run the figure scripts first")
    cells = [[fmt.format(v) if v is not None else "-" for v, (_, _, _, fmt) in zip(r, COLUMNS)]
             for r in rows]
    heads = [c[0] for c in COLUMNS]
    widths = [max(len(h), *(len(row[i]) for row in cells)) for i, h in enumerate(heads)]
    line = lambda items: "  ".join(x.ljust(w) for x, w in zip(items, widths))
    print(line(heads))
    print(line(["-" * w for w in widths]))
    for row in cells:
        print(line(row))
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(heads)
            w.writerows(cells)
        print("wrote", args.csv)


if __name__ == "__main__":
    main()
