"""Central configuration for the face change-detection prototype.

Every path, threshold, and setting lives here so the modules never hardcode
them. All lengths are in millimeters. Values marked TUNE are starting guesses
that must be validated on real meshes (milestones 1-3), not trusted blindly.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

DEFAULT_MESH = DATA_DIR / "head_mm.ply"

# --------------------------------------------------------------------------
# Mesh preparation
# --------------------------------------------------------------------------
UNITS = "mm"
TARGET_TRIANGLES = 100_000      # decimate big scans to about 1 mm spacing
UP_AXIS = "y"                   # Y is up in the working mesh; TUNE per scan source

# --------------------------------------------------------------------------
# Alignment (ICP)
# --------------------------------------------------------------------------
ICP = {
    "voxel_size": 2.0,                  # mm, downsampling before ICP
    "max_correspondence_distance": 5.0,  # mm; TUNE
    "max_iterations": 100,
    "rotation_tolerance_deg": 0.5,      # test pass criterion for known-transform test
    "translation_tolerance_mm": 0.5,    # test pass criterion for known-transform test
}

# --------------------------------------------------------------------------
# Heatmap
# --------------------------------------------------------------------------
HEATMAP = {
    "saturation_mm": 3.0,    # distances at or above this get the full color
    "colormap": "coolwarm",  # diverging: blue = inward, red = outward
}

# --------------------------------------------------------------------------
# Synthetic validation
# --------------------------------------------------------------------------
SYNTHETIC = {
    "bump_heights_mm": [1.0, 2.0, 3.0, 5.0],
    "bump_radius_mm": 15.0,   # TUNE
    "random_seed": 42,
    "noise_repeats": 5,       # no-change repeats used to estimate the noise floor
}

# --------------------------------------------------------------------------
# Body-part profiles (only "face" is implemented for now)
# --------------------------------------------------------------------------
# Stable regions are given as fractions of the head bounding box so they work
# at any scale. Format: (min_fraction, max_fraction) per axis, axes order x, y, z.
# These are placeholders: TUNE after looking at the mesh in the viewer.
PROFILES = {
    "face": {
        "stable_regions": {
            "forehead": ((0.25, 0.75), (0.70, 0.90), (0.40, 1.00)),
            "left_ear_area": ((0.00, 0.12), (0.40, 0.65), (0.10, 0.50)),
            "right_ear_area": ((0.88, 1.00), (0.40, 0.65), (0.10, 0.50)),
        },
        "landmark_metrics": [
            "mouth_width",
            "nose_tip_projection",
            "inter_ocular_distance",
        ],
    },
}
ACTIVE_PROFILE = "face"

# --------------------------------------------------------------------------
# Scan quality checks (rule-based). Thresholds are TUNE.
# --------------------------------------------------------------------------
QUALITY = {
    "max_hole_fraction_warn": 0.02,
    "max_hole_fraction_fail": 0.10,
    "max_alignment_rmse_mm_warn": 1.0,
    "max_alignment_rmse_mm_fail": 2.5,
    "min_vertex_spacing_mm": 0.3,
    "max_vertex_spacing_mm": 2.0,
}

# --------------------------------------------------------------------------
# Report writer (no paid APIs)
# --------------------------------------------------------------------------
REPORT = {
    "use_local_llm": True,                  # falls back to template text if False/unavailable
    "ollama_host": "http://localhost:11434",
    "llm_model": "qwen2.5:3b",              # 4 GB VRAM: stay at ~3B parameters
    "llm_fallback_model": "qwen2.5:1.5b",
    "max_paragraph_sentences": 3,
    "require_numbers_match": True,          # reject LLM text with numbers not in the results
    "disclaimer": (
        "This report is produced by a student visualization prototype. "
        "It is not a medical device and must not be used for diagnosis."
    ),
}
