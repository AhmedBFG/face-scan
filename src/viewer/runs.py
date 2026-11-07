"""Shared helpers for the figure scripts, so every script works on ANY prepared mesh
and keeps the results of different meshes apart.

Layout: results/<mesh file stem>/  m1_alignment.png, m2_heatmap.png, summary.json
Nothing is shared between mesh folders and nothing depends on what other folders
contain, so runs for different meshes can be compared side by side
(see src/viewer/compare_meshes.py). Existing files in a folder are overwritten by a
new run of the same mesh only.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np

import config
from src.core.mesh_io import clean_mesh, load_mesh, mesh_stats
from src.synthetic.sites import cheek_points  # noqa: F401  (kept here for older imports)


def load_target(mesh_arg=None):
    """Load and clean the mesh named on the command line (default: config.DEFAULT_MESH).
    Returns (mesh, path). The per-file scale from config.MESH_SCALES is applied."""
    path = Path(mesh_arg) if mesh_arg else config.DEFAULT_MESH
    if not path.exists():
        raise SystemExit(f"mesh not found: {path}\n(prepare raw meshes first with "
                         "src.core.prepare_mesh)")
    return clean_mesh(load_mesh(path)), path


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
