"""load_mesh must say clearly when a mesh file is missing: the real meshes are private (git
ignores data/*), so on a fresh clone the tests that need them must be SKIPPED with a reason
(see conftest.py), not fail with "Could not read any vertices"."""

import pytest

from src.core.mesh_io import MeshNotFound, load_mesh


def test_missing_file_raises_a_specific_error_that_names_the_file(tmp_path):
    with pytest.raises(MeshNotFound, match="nope_mm.ply"):
        load_mesh(tmp_path / "nope_mm.ply")
    assert issubclass(MeshNotFound, FileNotFoundError)


def test_existing_but_unreadable_file_is_a_different_error(tmp_path):
    empty = tmp_path / "empty.ply"
    empty.write_text("")
    with pytest.raises(ValueError):
        load_mesh(empty)
