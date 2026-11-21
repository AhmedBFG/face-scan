"""The figure scripts must work on any prepared mesh, keep each mesh's results in
its own folder, and not depend on whatever else is in results/."""

import json

import numpy as np
import open3d as o3d
import pytest

import config
from src.core.mesh_io import clean_mesh, load_mesh
from src.synthetic.sites import cheek_points
from src.viewer import alignment_figure, compare_meshes, heatmap_figure, runs, validation_figure


@pytest.fixture(scope="module")
def small_head(tmp_path_factory):
    """A smaller (x0.8) and thinner (30k triangles) head written as its own file, with a
    name that is NOT in config.MESH_SCALES, like a freshly prepared mesh."""
    mesh = clean_mesh(load_mesh())                 # head_mm.ply at its configured scale
    mesh = mesh.simplify_quadric_decimation(30_000)
    mesh.scale(0.8, center=(0.0, 0.0, 0.0))
    mesh.remove_unreferenced_vertices()
    path = tmp_path_factory.mktemp("meshes") / "small_head_mm.ply"
    o3d.io.write_triangle_mesh(str(path), mesh)
    return path


def test_out_dir_is_per_mesh_and_overridable(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    assert runs.out_dir_for("data/a_mm.ply") == tmp_path / "a_mm"
    assert runs.out_dir_for("data/a_mm.ply", tmp_path / "custom") == tmp_path / "custom"
    assert (tmp_path / "a_mm").is_dir() and (tmp_path / "custom").is_dir()


def test_hutubs_heads_are_added_on_request_and_counted_in_their_own_panel(tmp_path, monkeypatch):
    ours, hutubs = tmp_path / "data", tmp_path / "data" / "hutubs" / "prepared"
    hutubs.mkdir(parents=True)
    for f in (ours / "a_mm.ply", ours / "b_mm.ply", hutubs / "hutubs_pp1_mm.ply"):
        f.write_text("")
    monkeypatch.setattr(config, "DATA_DIR", ours)
    monkeypatch.setattr(config, "HUTUBS_DIR", hutubs)
    assert [p.name for p in runs.mesh_paths([])] == ["a_mm.ply", "b_mm.ply"]       # default: not included
    paths = runs.mesh_paths([], hutubs=True)
    assert runs.panel_labels(paths[:2]) == {"a_mm": "a_mm", "b_mm": "b_mm"}         # one panel per head
    labels = runs.panel_labels(paths)
    assert labels == {"a_mm": "ours (2 heads)", "b_mm": "ours (2 heads)", "hutubs_pp1_mm": "HUTUBS (1 heads)"}
    summed = runs.by_panel({"a_mm": 1, "b_mm": 2, "hutubs_pp1_mm": 5}, labels, sum)
    assert summed == {"ours (2 heads)": 3, "HUTUBS (1 heads)": 5}
    monkeypatch.setattr(config, "HUTUBS_DIR", tmp_path / "empty")
    with pytest.raises(SystemExit, match="no prepared heads"):
        runs.mesh_paths([], hutubs=True)


def test_a_file_that_is_no_mesh_and_a_mesh_in_metres_are_refused_with_a_message(tmp_path):
    text = tmp_path / "notes_mm.ply"
    text.write_text("not a mesh")
    with pytest.raises(SystemExit, match="is it a mesh file"):
        runs.load_target(text)
    metres = tmp_path / "head_in_metres.ply"                              # a 0.2 m sphere: 0.2 "mm" across
    o3d.io.write_triangle_mesh(str(metres), o3d.geometry.TriangleMesh.create_sphere(radius=0.1, resolution=20))
    with pytest.raises(SystemExit, match="not in millimetres"):
        runs.load_target(metres)


def test_mesh_stats_skips_the_slow_watertight_check_unless_asked():
    from src.core.mesh_io import mesh_stats
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=80.0, resolution=20)
    assert mesh_stats(sphere)["watertight"] is None and mesh_stats(sphere, watertight=True)["watertight"] is True


def test_missing_mesh_gives_clear_error():
    with pytest.raises(SystemExit):
        runs.load_target("data/does_not_exist.ply")


def test_both_scripts_work_on_another_mesh_and_fill_one_summary(small_head, tmp_path):
    out = tmp_path / "run_a"
    a = alignment_figure.run(small_head, out)
    h = heatmap_figure.run(small_head, out)

    assert (out / "m1_alignment.png").exists() and (out / "m2_heatmap.png").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert set(summary) == {"mesh", "alignment", "heatmap"}          # both scripts merged
    assert summary["mesh"]["file"] == "small_head_mm.ply"
    assert summary["mesh"]["scale_applied"] == 1.0                    # not rescaled by config

    assert a["rotation_error_deg"] < config.ICP["rotation_tolerance_deg"]
    assert a["point_error_mm"] < config.ICP["translation_tolerance_mm"]
    assert a["face_direction"] == config.FACE_AXIS
    # simulated +3 mm bump / -2 mm dent come back with the right sign and size
    assert h["bump_measured_mm"] == pytest.approx(heatmap_figure.BUMP_MM, abs=0.8)
    assert h["dent_measured_mm"] == pytest.approx(heatmap_figure.DENT_MM, abs=0.8)
    assert h["background_mean_abs_mm"] < 0.7
    assert h["cheek_snap_distance_mm"] < 15


def test_cheek_points_scale_with_the_head(small_head):
    """Cheek spots are chosen from head proportions, so a 0.8x head gives 0.8x offsets."""
    big, _ = runs.load_target(None)
    small, _ = runs.load_target(small_head)
    nb, pb, _ = cheek_points(np.asarray(big.vertices))
    ns, ps, _ = cheek_points(np.asarray(small.vertices))
    assert np.linalg.norm(pb - nb) == pytest.approx(np.linalg.norm(ps - ns) / 0.8, rel=0.15)
    assert nb[0] < 0 < pb[0] and ns[0] < 0 < ps[0]       # -x cheek and +x cheek


def test_runs_do_not_depend_on_other_results(small_head, tmp_path):
    """Same mesh, two different output folders (and junk next to them): same numbers."""
    (tmp_path / "junk.png").write_text("not a figure")
    first = heatmap_figure.run(small_head, tmp_path / "one")
    second = heatmap_figure.run(small_head, tmp_path / "two")
    assert first["bump_measured_mm"] == second["bump_measured_mm"]
    assert first["stats"] == second["stats"]
    assert (tmp_path / "junk.png").read_text() == "not a figure"


def test_compare_table_reads_all_mesh_folders(small_head, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    alignment_figure.run(small_head, tmp_path / "small_head_mm")
    heatmap_figure.run(small_head, tmp_path / "small_head_mm")
    # a second mesh folder with only the alignment part: heatmap columns show '-'
    other = tmp_path / "other_mm"
    other.mkdir()
    (other / "summary.json").write_text(json.dumps(
        {"mesh": {"file": "other_mm.ply", "n_triangles": 10, "vertex_spacing_mm": 1.0,
                  "scale_applied": 1.0},
         "alignment": {"rotation_error_deg": 0.1, "point_error_mm": 0.2, "rmse_mm": 0.3}}))
    rows = compare_meshes.collect()
    assert len(rows) == 2
    names = [r[0] for r in rows]
    assert names == sorted(names)                               # other_mm first, small_head second
    heat_col = [c[0] for c in compare_meshes.COLUMNS].index("bump 3.0 ->")
    assert rows[0][heat_col] is None and rows[1][heat_col] is not None


def test_validation_figure_works_on_another_mesh(small_head, tmp_path):
    """Milestone 3 script on a head that is not the default: files, summary, sane numbers."""
    out = tmp_path / "val"
    s = validation_figure.run(small_head, out, quick=True)
    assert (out / "m3_validation.png").exists() and (out / "m3_trials.csv").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert "validation" in summary and summary["mesh"]["file"] == "small_head_mm.ply"
    assert 0.1 < s["noise_floor_mm"] < 1.0
    assert s["per_height"]["5"]["found_mean_mm"] == pytest.approx(5.0, abs=1.3)
    assert s["overall"]["n"] == len(config.SYNTHETIC["bump_heights_mm"]) * 4   # 4 sites, 1 trial each
    assert len((out / "m3_trials.csv").read_text().splitlines()) == s["overall"]["n"] + 1
