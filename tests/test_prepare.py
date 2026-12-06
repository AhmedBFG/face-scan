"""Tests for the mesh preparation tool.

Main idea: take the known-good head_mm.ply, scramble it the way a foreign file
might arrive (other axes up, face another way, other units, an extra loose piece,
an offset), run prepare(), and require the original back. Because the ground truth
is known this checks orientation, scale, piece removal and "no mirroring" at once.
"""

import sys

import numpy as np
import open3d as o3d
import pytest
from scipy.spatial import cKDTree

import config
from src.core import prepare_mesh as pm
from src.core.mesh_io import clean_mesh, load_mesh
from src.core.orientation import detect_up, find_nose_tip


@pytest.fixture(scope="module")
def original():
    """head_mm.ply as stored (scale 1.0 on purpose: the raw file is the reference),
    thinned to 30k triangles so the tests stay fast and never reach the decimation
    limit (decimation itself is tested through the real female_head file)."""
    mesh = clean_mesh(load_mesh(scale=1.0)).simplify_quadric_decimation(30_000)
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def scrambled(original, up, face, unit_divisor, extra_piece=True, shift=(40.0, -25.0, 70.0)):
    """Re-express `original` with axes `up`/`face`, in units 1/unit_divisor, plus junk."""
    R = pm.rotation_from_up_face(pm._unit_vector(up), pm._unit_vector(face))  # input -> canonical
    v = np.asarray(original.vertices) @ R / unit_divisor + np.asarray(shift) / unit_divisor
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),
                                     o3d.utility.Vector3iVector(np.asarray(original.triangles)))
    if extra_piece:                                       # like an eyeball floating in the file
        ball = o3d.geometry.TriangleMesh.create_sphere(radius=12.0 / unit_divisor)
        ball.translate(np.asarray(shift) / unit_divisor + 5.0 / unit_divisor)
        mesh += ball
    return mesh


def mean_nn_distance(a, b):
    """Mean nearest-neighbour distance from vertices of a to vertices of b, both
    moved so their bounding-box centers coincide (the tool centers its output)."""
    va, vb = np.asarray(a.vertices), np.asarray(b.vertices)
    va = va - (va.min(0) + va.max(0)) / 2
    vb = vb - (vb.min(0) + vb.max(0)) / 2
    return float(cKDTree(vb).query(va)[0].mean())


def test_rotation_is_proper_and_maps_axes():
    R = pm.rotation_from_up_face(pm._unit_vector("+z"), pm._unit_vector("-y"))
    assert np.linalg.det(R) == pytest.approx(1.0)
    assert R @ np.array([0, 0, 1.0]) == pytest.approx([0, 1, 0])    # up -> +Y
    assert R @ np.array([0, -1.0, 0]) == pytest.approx([0, 0, 1])   # face -> +Z
    with pytest.raises(ValueError):
        pm.rotation_from_up_face([0, 1, 0], [0, 1, 0])


def test_units_header_and_guess(tmp_path):
    f = tmp_path / "a.obj"
    f.write_text("# This file uses centimeters as units for non-parametric coordinates.\nv 0 0 0\n")
    assert pm.read_units_hint(f) == "cm"
    f.write_text("# units: millimeters\nv 0 0 0\n")
    assert pm.read_units_hint(f) == "mm"
    f.write_text("v 0 0 0\n")
    assert pm.read_units_hint(f) is None
    # a unit word only as a whole word: these once read a millimetre mesh as metres (x1000) or inches
    for line in ("# exported with default parameters", "# diameter 12", "# pinch to zoom"):
        f.write_text(line + "\nv 0 0 0\n")
        assert pm.read_units_hint(f) is None, line
    f.write_text("# units: metres\nv 0 0 0\n")
    assert pm.read_units_hint(f) == "m"
    assert pm.guess_units(0.4) == "m" and pm.guess_units(35.0) == "cm" and pm.guess_units(350.0) == "mm"


@pytest.mark.parametrize("up,face,divisor,units", [
    ("+z", "-y", 10.0, "cm"),      # like the Maya female_head.obj
    ("-x", "+z", 1.0, "mm"),
    ("+y", "-z", 1000.0, "m"),     # upright but turned around
])
def test_scrambled_head_is_restored(original, up, face, divisor, units):
    raw = scrambled(original, up, face, divisor)
    out, report = pm.prepare(raw, units)

    # same shape back: a mirrored or wrongly rotated result would be far off
    assert mean_nn_distance(out, original) < 0.5
    # canonical orientation, checked with the project's own detectors
    v = np.asarray(out.vertices)
    assert detect_up(v)[0] == "+y"
    assert find_nose_tip(v)[0] == "+z"
    # loose piece dropped
    assert report.get("pieces_found") == 2
    assert len(out.triangles) == pytest.approx(len(original.triangles), rel=0.01)
    # scale restored
    assert np.ptp(v, axis=0) == pytest.approx(np.ptp(np.asarray(original.vertices), axis=0), abs=1.0)


def test_explicit_up_and_face_overrides(original):
    raw = scrambled(original, "+z", "-y", 10.0, extra_piece=False)
    out, report = pm.prepare(raw, "cm", up="+z", face="-y")
    assert mean_nn_distance(out, original) < 0.5
    assert "up_ratio" not in report and "face_margin" not in report   # nothing was guessed


def test_keep_all_components_flag(original):
    raw = scrambled(original, "+z", "-y", 10.0)
    out, report = pm.prepare(raw, "cm", keep_all_components=True)
    assert "pieces_found" not in report
    assert len(out.triangles) > len(original.triangles)


def test_wrong_units_are_flagged(original):
    raw = scrambled(original, "+z", "-y", 10.0, extra_piece=False)
    _, report = pm.prepare(raw, "mm")     # claims mm although it is cm: head 10x too small
    assert any("head width" in w for w in report["warnings"])


def test_cli_refuses_to_overwrite(tmp_path, monkeypatch, original):
    src = tmp_path / "in.ply"
    o3d.io.write_triangle_mesh(str(src), original)
    dst = tmp_path / "out.ply"
    dst.write_text("precious")
    monkeypatch.setattr(sys, "argv", ["prepare_mesh", str(src), "--out", str(dst), "--units", "mm"])
    with pytest.raises(SystemExit):
        pm.main()
    assert dst.read_text() == "precious"


def test_cli_end_to_end(tmp_path, monkeypatch, original):
    src = tmp_path / "in.ply"
    o3d.io.write_triangle_mesh(str(src), scrambled(original, "+z", "-y", 10.0))
    dst = tmp_path / "out.ply"
    monkeypatch.setattr(sys, "argv", ["prepare_mesh", str(src), "--out", str(dst), "--units", "cm", "--no-figure"])
    pm.main()
    assert mean_nn_distance(load_mesh(dst), original) < 0.5


FEMALE = config.DATA_DIR / "female_head.obj"


@pytest.mark.skipif(not FEMALE.exists(), reason="data/female_head.obj not present")
def test_real_female_head_is_prepared_correctly():
    raw = pm.load_raw(FEMALE)
    units = pm.read_units_hint(FEMALE)
    assert units == "cm"
    out, report = pm.prepare(raw, units)
    v = np.asarray(out.vertices)
    assert detect_up(v)[0] == "+y"
    assert find_nose_tip(v)[0] == "+z"
    assert all(c >= config.ICP["min_region_points"] for c in report["stable_region_vertices"].values())
    lo, hi = config.PREPARE["typical_head_width_mm"]
    assert lo <= report["head_width_mm"] <= hi
