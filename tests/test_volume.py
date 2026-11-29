"""The volume check (src/viewer/volume_figure.py) on the real head: a known bump's volume is found in the right
region and noise alone adds none. Skipped when the private mesh is missing; about 5 seconds."""
import pytest

import config
from src.viewer import volume_figure


def test_a_known_bump_volume_is_found_and_noise_adds_none(tmp_path):
    if not config.DEFAULT_MESH.exists():
        pytest.skip("needs the private mesh data/head_mm.ply")
    s = volume_figure.run(heights=(3.0, -3.0), trials=1, noise_repeats=5, out_dir=tmp_path, progress=lambda line: None)
    assert s["false_volume_ml_max"] == 0.0                     # counted above the floor only: noise is not volume
    assert 0.6 < s["found_fraction_by_height"]["3"] < 1.05 and 0.6 < s["found_fraction_by_height"]["-3"] < 1.05
    assert (tmp_path / "m8_volume.png").exists()
