"""Noise sweep tests: pooling several heads into one row and the README table, on made-up rows."""

import config
from src.viewer import noise_sweep


def row(floor, found, always, verdict="pass"):
    return {"noise_floor_mm": floor, "always_found_mm": always, "quality_noise_verdict": verdict,
            "per_height": {h: {"n": 12, "found": f, "read_mm": float(h)} for h, f in zip(("1", "2"), found)}}


def test_pooling_sums_bumps_takes_the_worst_height_and_the_worst_verdict():
    p = noise_sweep.pool([row(0.4, (12, 12), 1.0), row(0.8, (6, 12), 2.0, "warn")])
    assert abs(p["noise_floor_mean_mm"] - 0.6) < 1e-9 and p["noise_floor_max_mm"] == 0.8
    assert p["found"] == {"1": 18, "2": 24} and p["n"] == {"1": 24, "2": 24}
    assert p["always_found_mm"] == 2.0 and p["quality_noise_verdict"] == "warn"
    assert noise_sweep.pool([row(0.4, (12, 12), 1.0), row(0.4, (0, 0), None)])["always_found_mm"] is None


def test_the_table_has_one_line_per_level_and_says_when_nothing_was_always_found():
    pooled = {"independent:0.3": noise_sweep.pool([row(0.4, (12, 12), 1.0)]),
              "smooth:1": noise_sweep.pool([row(1.9, (0, 3), None, "pass")])}
    lines = noise_sweep.markdown_table(pooled).splitlines()
    assert len(lines) == 2 + 2 and "found at 1 mm" in lines[0]
    assert "100%" in lines[2] and "1 mm" in lines[2]
    assert "none up to 2 mm" in lines[3] and "PASS" in lines[3] and "0%" in lines[3] and "25%" in lines[3]


def test_every_level_of_the_sweep_is_listed_in_config_order():
    levels = noise_sweep.levels()
    assert levels[0] == ("independent", config.NOISE_SWEEP["independent_mm"][0])
    assert len(levels) == len(config.NOISE_SWEEP["independent_mm"]) + len(config.NOISE_SWEEP["smooth_mm"])
