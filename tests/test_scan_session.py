"""Simulated scan session tests: two scan files that differ in sampling, noise, pose and a hidden change.
The head-based tests need the private mesh and are skipped without it (tests/conftest.py)."""

import json
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

import config
from src.ai.quality import hole_report
from src.core.mesh_io import clean_mesh, load_mesh
from src.synthetic import scan_session


@pytest.fixture(scope="module")
def head():
    return clean_mesh(load_mesh())


def test_noise_has_the_requested_size_and_smooth_noise_is_shared_by_neighbours():
    rng = np.random.default_rng(0)
    points = rng.uniform(0, 60, size=(6000, 3))                       # a cloud with a few mm between neighbours
    independent = scan_session._noise(points, 0.5, "independent", rng)
    smooth = scan_session._noise(points, 0.5, "smooth", rng)
    assert np.allclose(independent.std(), 0.5, rtol=0.05) and np.allclose(smooth.std(), 0.5, rtol=0.001)
    near = np.argsort(np.linalg.norm(points[:, None] - points[None], axis=2)[:200], axis=1)[:, 1]   # nearest neighbour
    gap = lambda n: np.std(n[:200] - n[near])
    assert gap(smooth) < 0.6 * gap(independent)                       # neighbours move together only for smooth noise


def test_a_coarse_head_is_thinned_less_so_a_good_scanner_does_not_warn_about_point_density():
    """Found by running sessions on female_head (2.8 mm between points): thinning to 55-80% made 3.3 mm and
    a 'good scanner' got a density WARN from the sampling alone."""
    from src.ai.quality import check_scan
    coarse = o3d.geometry.TriangleMesh.create_sphere(radius=80.0, resolution=75)         # about 2.7 mm between points
    coarse.compute_vertex_normals()
    rng = np.random.default_rng(1)
    shares = [scan_session._keep_share(coarse, rng) for _ in range(20)]
    assert min(shares) > 0.85 and max(shares) < 1.0                                      # barely thinned
    fine = o3d.geometry.TriangleMesh.create_sphere(radius=80.0, resolution=120)          # about 1.7 mm
    assert max(scan_session._keep_share(fine, rng) for _ in range(20)) <= config.SIM_SESSION["keep_triangles"][1]
    scan = scan_session._scan(coarse, config.SIM_SESSION["presets"]["good scanner"], rng, [], np.zeros(3))
    assert next(c for c in check_scan(scan) if c["name"] == "point density")["verdict"] == "pass"


def test_a_session_writes_two_different_scan_files_with_the_truth_beside_them(head, tmp_path):
    t = scan_session.make_session(head, "poor scanner", "head", seed=3, out_dir=tmp_path)
    a, b = (o3d.io.read_triangle_mesh(t[k]) for k in ("first", "second"))
    assert len(a.vertices) != len(b.vertices) and max(len(a.vertices), len(b.vertices)) < len(head.vertices)
    assert t["points"] == [len(a.vertices), len(b.vertices)]
    for k in ("first", "second"):                                     # the truth is next to BOTH files
        assert json.loads(Path(t[k]).with_suffix(".sim.json").read_text()) == t
    assert t["bump_mm"] == config.SIM_SESSION["bump_mm"] and t["noise_kind"] == "smooth"
    assert hole_report(a)["n_holes"] >= 1                             # the poor scanner leaves a hole at the chin


def test_the_hidden_truth_is_only_used_against_the_first_scan_of_its_own_session(head, tmp_path, monkeypatch):
    """Found while building folder mode: the report trusted any scan's .sim.json, so a scan from ANOTHER session
    (easy to mix up in a folder of visits) was reported with a hidden change it does not have against this first scan."""
    from src.ai import report
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    s1 = scan_session.make_session(head, "good scanner", "head", seed=11, out_dir=tmp_path)
    s2 = scan_session.make_session(head, "good scanner", "head", seed=12, out_dir=tmp_path)
    own, _ = report.run(s1["first"], s1["second"], use_llm=False, out_pdf=tmp_path / "own.pdf")
    assert own["session"] == s1 and own["foreign_session"] is None
    other, _ = report.run(s1["first"], s2["second"], use_llm=False, out_pdf=tmp_path / "other.pdf")
    assert other["session"] is None and other["simulated"] and other["foreign_session"] == s2
    assert any("not made in the same session" in line for line in report.limits(other))


def test_a_good_scanner_has_no_hole_the_same_seed_repeats_and_files_are_never_overwritten(head, tmp_path):
    t1 = scan_session.make_session(head, "good scanner", "head", seed=5, out_dir=tmp_path)
    t2 = scan_session.make_session(head, "good scanner", "head", seed=5, out_dir=tmp_path)
    assert hole_report(o3d.io.read_triangle_mesh(t1["first"]))["n_holes"] == 0
    assert t1["points"] == t2["points"] and t1["seed"] == t2["seed"]
    assert len({t1["first"], t1["second"], t2["first"], t2["second"]}) == 4       # four different files
    assert len(list(tmp_path.glob("*.ply"))) == 4


def test_an_unknown_scanner_is_refused(head, tmp_path):
    with pytest.raises(ValueError, match="unknown scanner"):
        scan_session.make_session(head, "perfect scanner", "head", out_dir=tmp_path)
