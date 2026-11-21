"""Shared helpers for the figure scripts, so every script works on ANY prepared mesh
and keeps the results of different meshes apart.

Layout: results/<mesh file stem>/  m1_alignment.png, m2_heatmap.png, summary.json
Nothing is shared between mesh folders and nothing depends on what other folders
contain, so runs for different meshes can be compared side by side
(see src/viewer/compare_meshes.py). Existing files in a folder are overwritten by a
new run of the same mesh only.
"""

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import config
from src.core.mesh_io import clean_mesh, load_mesh, mesh_stats


def load_target(mesh_arg=None):
    """Load and clean the mesh named on the command line (default: config.DEFAULT_MESH).
    Returns (mesh, path). The per-file scale from config.MESH_SCALES is applied."""
    path = Path(mesh_arg) if mesh_arg else config.DEFAULT_MESH
    if not path.exists():
        raise SystemExit(f"mesh not found: {path}\n(prepare raw meshes first with "
                         "src.core.prepare_mesh)")
    try:
        mesh = clean_mesh(load_mesh(path))
    except ValueError as e:                      # a file that is not a mesh: a message, not a traceback
        raise SystemExit(f"{e}\n(is it a mesh file? prepare raw meshes with src.core.prepare_mesh)") from None
    size = float(max(mesh.get_max_bound() - mesh.get_min_bound()))
    if size < config.PREPARE["min_plausible_extent_mm"]:
        raise SystemExit(f"{path} is only {size:g} mm across: it is not in millimetres (a head is about 200 mm). "
                         "Prepare it first with src.core.prepare_mesh (--units m for metres).")
    return mesh, path


def mesh_paths(meshes, hutubs=False):
    """The meshes named on the command line, else every data/*_mm.ply; hutubs=True adds the prepared
    HUTUBS heads (config.HUTUBS_DIR). PowerShell does not expand * for Python, hence the flag."""
    paths = [Path(m) for m in meshes] or sorted(config.DATA_DIR.glob("*_mm.ply"))
    if hutubs:
        extra = sorted(config.HUTUBS_DIR.glob("*_mm.ply"))
        if not extra:
            raise SystemExit(f"--hutubs: no prepared heads in {config.HUTUBS_DIR} (see the README)")
        paths += extra
    return paths


def panel_labels(paths):
    """{mesh stem: the figure panel it is counted in}. Every head is its own panel, unless HUTUBS heads
    are among them: then there are two panels, our heads and the HUTUBS heads (58 panels would be
    unreadable, and the two sources differ: HUTUBS meshes are closed, smooth and denser)."""
    hutubs = config.HUTUBS_DIR.resolve()
    group = {Path(p).stem: "HUTUBS" if Path(p).resolve().parent == hutubs else "ours" for p in paths}
    if "HUTUBS" not in group.values():
        return {stem: stem for stem in group}
    count = Counter(group.values())
    return {stem: f"{g} ({count[g]} heads)" for stem, g in group.items()}


def by_panel(results, labels, combine):
    """{panel label: combine(list of the per-head results counted in it)}, panels in first-seen order."""
    panels = {}
    for name, r in results.items():
        panels.setdefault(labels[name], []).append(r)
    return {label: combine(rows) for label, rows in panels.items()}


def out_dir_for(mesh_path, out_dir=None):
    """results/<stem>/ unless an explicit folder is given. Created if missing."""
    d = Path(out_dir) if out_dir else config.RESULTS_DIR / Path(mesh_path).stem
    d.mkdir(parents=True, exist_ok=True)
    return d


def scale_of(mesh_path):
    return config.MESH_SCALES.get(Path(mesh_path).name, 1.0)


def update_summary(out_dir, mesh_path, mesh, section, values):
    """Merge `values` under `section` into out_dir/summary.json (mesh facts included),
    so the alignment and heatmap scripts can fill one file independently."""
    f = Path(out_dir) / "summary.json"
    data = json.loads(f.read_text()) if f.exists() else {}
    st = mesh_stats(mesh)
    data["mesh"] = {
        "file": Path(mesh_path).name,
        "scale_applied": scale_of(mesh_path),
        "extent_mm": [round(x, 1) for x in st["extent_mm"]],
        "n_triangles": st["n_triangles"],
        "vertex_spacing_mm": round(st["approx_vertex_spacing_mm"], 2),
    }
    data[section] = values
    data[section]["run_at"] = datetime.now().isoformat(timespec="seconds")
    f.write_text(json.dumps(data, indent=2))
    return f
