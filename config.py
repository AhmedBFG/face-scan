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
# 55 real heads of the HUTUBS database (TU Berlin, CC BY 4.0, doi 10.14279/depositonce-8487), prepared
# with prepare_mesh. A subfolder on purpose: the scripts that take every data/*_mm.ply by default do
# not pick them up; the network comparisons add them with --hutubs.
HUTUBS_DIR = DATA_DIR / "hutubs" / "prepared"

# --------------------------------------------------------------------------
# Mesh preparation
# --------------------------------------------------------------------------
UNITS = "mm"
TARGET_TRIANGLES = 100_000      # decimate big scans to about 1 mm spacing
UP_AXIS = "y"                   # Y is up in the working mesh; TUNE per scan source
# Direction the face looks, as sign + axis. Detected from geometry by
# src/core/orientation.py (nose-tip test); confirm in the viewer, then keep here.
FACE_AXIS = "+z"
# Multiplier applied when a mesh is loaded, looked up BY FILE NAME; files not listed
# get 1.0 (= trust the file as millimeters). Meshes made by src/core/prepare_mesh.py
# are already converted to real mm and must not be listed here.
# head_mm.ply is the one legacy file that needs a factor:
# ESTIMATE, NOT A MEASUREMENT. The raw head in head_mm.ply is ~81 wide, ~100 deep
# and ~77 from nose tip to top; typical adult values are ~150, ~190 and ~160 mm,
# i.e. factors of 1.85, 1.9 and 2.1. 1.9 is the middle of those. Replace it by a
# measured value (e.g. inter-ocular distance, ~60-65 mm in adults) as soon as
# possible, and do not rescale anywhere else. Absolute mm values in results are
# only as good as this number; relative comparisons between scans are unaffected.
# (Raw-file numbers quoted in comments below are BEFORE this factor.)
MESH_SCALES = {"head_mm.ply": 1.9}

# Mesh preparation tool (src/core/prepare_mesh.py)
PREPARE = {
    "keep_largest_component_only": True,  # drop eyeballs, teeth, stray pieces
    "neck_search_fraction": (0.25, 0.70),  # where along the height to look for the neck
    "min_orientation_margin": 2.0,        # face-axis confidence below this -> warning (TUNE)
    "typical_head_width_mm": (130.0, 190.0),   # sanity range after unit conversion (head incl. ears)
    # The comparison scripts refuse a mesh whose largest side is below this: a head in metres is 0.28
    # "mm" and in cm 28; either runs for minutes and ends in a meaningless alignment failure.
    "min_plausible_extent_mm": 50.0,
}

# --------------------------------------------------------------------------
# Alignment (ICP)
# --------------------------------------------------------------------------
ICP = {
    "voxel_size": 2.0,                  # mm, downsampling before ICP
    "max_correspondence_distance": 5.0,  # mm; TUNE
    "max_iterations": 100,
    "rotation_tolerance_deg": 0.5,      # test pass criterion for known-transform test
    "translation_tolerance_mm": 0.5,    # test pass criterion for known-transform test
    "region_margin_mm": 10.0,           # slack when picking source points inside a stable
                                        # region after coarse alignment (pose still off)
    "refine_rounds": 2,                 # re-pick source region points with the refined pose
    "min_region_points": 200,           # fewer points than this: refuse to align
    # Start guess: move the top-of-head centroid of the source onto the target's. The band is how
    # far down from the highest point to look; ~80 mm is the top 40% of an adult head, so it is
    # the same part of the head whatever else (neck, shoulders) the scan includes. TUNE.
    "start_band_mm": 80.0,
    # Alarm: after ICP the result is checked on the exact stable regions; a wrong alignment
    # would otherwise produce a heatmap full of fake changes. The RMSE limit is
    # QUALITY["max_alignment_rmse_mm_fail"]; a correct alignment has fitness ~1.0. TUNE.
    "min_fitness": 0.8,
}

# --------------------------------------------------------------------------
# Heatmap
# --------------------------------------------------------------------------
HEATMAP = {
    "saturation_mm": 3.0,    # distances at or above this get the full color
    "colormap": "coolwarm",  # diverging: blue = inward, red = outward
    # Vertices whose nearest point on the reference is farther than this are shown
    # gray and left out of the statistics. Beyond ~15 mm "nearest surface" usually
    # means the scans do not overlap there (open back, cropped neck), not real change,
    # and the distance would be meaningless. TUNE.
    "max_valid_distance_mm": 15.0,
}

# --------------------------------------------------------------------------
# Synthetic validation
# --------------------------------------------------------------------------
SYNTHETIC = {
    "bump_heights_mm": [1.0, 2.0, 3.0, 5.0],
    "bump_radius_mm": 20.0,   # TUNE
    "random_seed": 42,
    # No-change repeats used to estimate the noise floor, which is the LARGEST false change seen.
    # With 5 repeats one lucky run sets a low floor and flatters every detection; 20 is a much
    # steadier maximum and costs only ~8 s more per mesh.
    "noise_repeats": 20,
    # Everything below is a modelling assumption of the harness, not a measurement.
    "sensor_noise_mm": 0.3,   # per-vertex Gaussian noise added to each simulated scan; real
                              # scanner accuracy is unknown (hardware undecided). TUNE.
    # "independent": every vertex gets its own noise (what every result so far used). "smooth": the same
    # size of noise, but neighbouring vertices move together (a slow wave over ~6 mm, like a real
    # scanner or a scanner app that smooths its output). The noise sweep (src/viewer/noise_sweep.py)
    # uses both to show how the detection limit depends on the kind of noise.
    "noise_kind": "independent",
    "trials_per_cell": 3,     # repeats per (site, height) with different random motion/noise
    "max_rotation_deg": 10.0,  # random rigid motion applied before alignment ...
    "max_shift_mm": 15.0,
    "motion_min_fraction": 0.3,  # ... each trial draws angle and shift between this x max and the max
    # Before looking for the strongest change, every vertex of the signed-distance field
    # is replaced by the mean over its k nearest vertices. A fixed radius does not work:
    # on sparse parts of a mesh (back of the head on female_head) a radius holds 1-3
    # vertices, noise is not averaged away, and the maximum over ~20k vertices then lands
    # near 4 sigma. With k = 30 noise shrinks by sqrt(30) everywhere, while the
    # averaging patch (radius ~6 mm on dense meshes) stays well below a bump. TUNE.
    "smoothing_neighbours": 30,
    # Where changes are looked for: the head plus a strip below the neck line (given as a
    # fraction of the head height). On head_mm.ply the neck line sits at jaw level, so
    # without the strip the chin would be outside the evaluated area. The shoulders stay out:
    # they carry the lever-arm alignment error and are not part of a face study. TUNE.
    "eval_below_neck_fraction": 0.3,
}

# Noise sweep (src/viewer/noise_sweep.py): the validation repeated at several noise levels, because the
# real scanner's noise is unknown. Standard deviation of the noise per point, in mm. Independent noise
# goes up to 1.5 mm (past the quality check's fail line, roughness 0.75 mm ~ 1 mm of noise); smooth
# noise stops at 1.0 mm. The first value of each list is the level every earlier result used.
NOISE_SWEEP = {
    "independent_mm": (0.3, 0.6, 1.0, 1.5),
    "smooth_mm": (0.3, 0.6, 1.0),
}

# Simulated scan session (src/synthetic/scan_session.py, the UI button "Simulated scan session"): two
# separate scan FILES made from one head the way a scanner would deliver them, then compared by the real
# pipeline. The three "scanners" are not devices: they are rows of the noise sweep (README), so the
# result shows what the pipeline would say for noise of that kind.
SIM_SESSION = {
    "presets": {
        "good scanner": {"noise_mm": 0.3, "noise_kind": "independent", "hole_radius_mm": 0.0},
        "typical scanner": {"noise_mm": 0.3, "noise_kind": "smooth", "hole_radius_mm": 0.0},
        "poor scanner": {"noise_mm": 0.6, "noise_kind": "smooth", "hole_radius_mm": 20.0},
    },
    "default": "typical scanner",
    "bump_mm": 3.0, "dent_mm": -2.0,        # the hidden change in the second scan (right cheek / left cheek)
    # Each scan keeps a random share of the source head's triangles (quadric decimation), so the two files
    # have different points and triangles, as two real scans would. They never share a vertex.
    "keep_triangles": (0.55, 0.80),
    "dir": DATA_DIR / "sim_scans",          # inside data/: git-ignored; new names every time, nothing is overwritten
}

# --------------------------------------------------------------------------
# Face landmarks (src/metrics/landmarks.py): render a front view of the mesh, detect landmarks
# with MediaPipe, cast the pixel back onto the mesh for an exact 3D point
# --------------------------------------------------------------------------
LANDMARKS = {
    # MediaPipe Face Landmarker bundle (3.76 MB). Downloaded once by hand into models/ (git-ignored):
    #   curl -L -o models/face_landmarker.task <model_url>
    # sha256 of the file used for the results in the README is below. License: third-party mirrors state
    # Apache 2.0; Google's own model card was not checked.
    "model": MODELS_DIR / "face_landmarker.task",
    "model_url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
                 "float16/latest/face_landmarker.task",
    "model_sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    # Detector / presence thresholds. An untextured render is less face-like than a photo, so these are
    # below the library default of 0.5. TUNE.
    "min_confidence": 0.3,
    "render": {
        "size_px": 768,
        "distance_mm": 600.0,          # camera distance, like a selfie
        "head_margin": 0.62,           # half the picture = this x (head height + the strip below)
        # extra strip below the neck line, as a fraction of the head height: on head_mm the neck line is at
        # jaw level and the chin was cut out of the picture. Compared on both heads (usable distances of 10):
        # no strip 7, this strip 8, a second pass framed on the face found 6.
        "below_neck_fraction": 0.3,
        # directions towards the light, tried in order until a face is found: upper right (the usual
        # case), then straight on, then upper left. A different light changes the shading just enough
        # to rescue the occasional render where the detector loses the face.
        "lights": ((0.35, 0.45, 1.0), (0.0, 0.0, 1.0), (-0.35, 0.45, 1.0)),
        "skin_rgb": (224, 172, 150),   # a skin tone: the detector was trained on photos
        "background": 0.55,            # grey
    },
    # A landmark between pixels is bilinearly interpolated from 4 neighbours, but only if their 3D
    # points lie within this distance of each other (otherwise the pixel is at a silhouette edge).
    "max_pixel_gap_mm": 5.0,
    # Landmark harness (src/synthetic/landmark_harness.py): scans of the SAME face re-measured with the
    # simulated motion and sensor noise of SYNTHETIC. The noise floor of a metric is the largest
    # deviation from its mean over `repeats`.
    "harness": {
        "repeats": 20,
        # A metric whose noise floor is above this is flagged "not usable" for this mesh: a change of that
        # size cannot be told from detector jitter. Measured: 1.4-2.5 mm for four of the five metrics on
        # both heads; nose-to-chin 4.0 mm (female_head) and 35.7 mm (head_mm, beard). TUNE.
        "max_usable_noise_mm": 3.0,
        "stretch_shifts_mm": (1.0, 2.0, 4.0),   # each mouth corner is moved outward by this much
        "stretch_repeats": 6,                   # scans per stretch size (and for the unchanged mouth)
        "stretch_radius_mm": 10.0,              # extent of the stretch around each corner
    },
}

# --------------------------------------------------------------------------
# Body-part profiles (only "face" is implemented for now)
# --------------------------------------------------------------------------
# Stable regions are given as fractions of the head bounding box so they work
# at any scale. Format: (min_fraction, max_fraction) per axis, axes order x, y, z.
# These are placeholders: TUNE after looking at the mesh in the viewer.
PROFILES = {
    "face": {
        # The scan is a bust (head + neck + shoulders). Fractions below are of the
        # CRANIUM box, so first drop everything below this fraction of the full
        # height along the up axis. In head_mm.ply the jaw/neck narrows to its
        # minimum at raw y~14 (fraction 0.59); cropping there removes neck and
        # shoulders, which would otherwise widen the box to +-58 instead of +-41.
        # method "neck": find the neck automatically per mesh (narrowest slice, see
        # orientation.find_neck_height) so differently framed busts work; on
        # head_mm.ply it gives 0.593, the value tuned by hand. method "fixed" (or a
        # failed neck search) uses min_fraction.
        "head_crop": {"axis": "y", "method": "neck", "min_fraction": 0.59},
        "stable_regions": {
            # Tuned on head_mm.ply (raw cranium box: x +-41, y 14..106, z -42..58).
            # Forehead: raw y 72-95, z -9..58. Ear level: the head is widest at raw
            # y 25-55, z -18..12. The side patches face sideways, so they pin down
            # the x-translation that the forehead alone cannot.
            "forehead": ((0.25, 0.75), (0.65, 0.90), (0.40, 1.00)),
            # Anatomical names assume a right-handed frame, Y up, face along +Z, mesh
            # not mirrored: then +X is the subject's LEFT (the viewer's right when
            # looking at the face). A mirrored scan source would swap the names;
            # alignment itself does not care, the boxes are symmetric.
            "right_ear_area": ((0.00, 0.12), (0.12, 0.45), (0.25, 0.55)),
            "left_ear_area": ((0.88, 1.00), (0.12, 0.45), (0.25, 0.55)),
        },
        # Where the validation harness puts its test bumps (src/synthetic/sites.py). Lengths are
        # FRACTIONS of the head (half-width, height or depth), so they do not depend on scale.
        "sites": {
            # cheeks: from the nose tip, sideways / down / back (proportions of the spot picked by
            # hand on head_mm.ply)
            "cheek": {"sideways": 0.58, "down": 0.057, "back": 0.21},
            # chin: found from the edge under the chin (method in sites.find_chin)
            "chin": {
                "strip_fractions": (0.08, 0.14, 0.22),  # mid-line strip half-widths to try (x half-width)
                "bin_mm": (2.0, 3.0, 4.0, 6.0),         # height bins to try; finest that gives a gap-free profile
                "max_empty_fraction": 0.05,             # a profile with more empty bins than this is too sparse
                "face_part_depth": 0.3,                 # the face part of the profile: nose down to this x depth
                "search_depth": 0.9,                    # profile is built from the nose down to this x depth
                "front_depth": 0.6,                     # only vertices within this x depth of the nose tip (front of head)
                "nose_margin": 0.01,                    # profile starts this x depth below the nose tip
                "start_below_nose": 0.12,               # edge search starts here (skips the nose underside, ~15 mm drop)
                "drop_fraction": 0.12,                  # the edge: profile falls by this x depth ...
                "window_mm": 10.0,                      # ... within this many mm
                "gap_mm": 8.0,                          # empty stretch this long = mesh ends under the chin
                "pad_above_edge": 0.10,                 # chin site = this x depth above the edge (middle of the chin pad)
                "plausible_below_nose": (0.2, 0.6),     # chin must lie this x depth below the nose, else it is a guess
                "guess_below_nose": 0.35,               # the guess: this x depth below the nose
                "guess_front": 0.15,                    # (guess only) how far back from the nose tip
                "reach_mm": 3.0,                        # take the most forward vertex within this of the chin height
            },
        },
        # Indices into MediaPipe's 478-point face mesh. right / left are the SUBJECT's: the subject's
        # right is on the image left and at -X. Checked by eye on both heads (labelled overlay).
        "landmarks": {
            "indices": {
                "nose_tip": 1, "chin": 152,
                "eye_outer_right": 33, "eye_outer_left": 263,      # outer corners of the eyes
                "mouth_right": 61, "mouth_left": 291,              # mouth corners
                "nose_wing_right": 129, "nose_wing_left": 358,     # outer edges of the nose wings
            },
        },
        # Distances in mm (definitions in src/metrics/landmarks.py). All are rigid-motion invariant, so a
        # scan can be measured in any pose.
        "landmark_metrics": [
            "inter_ocular_distance",   # between the outer eye corners
            "mouth_width",
            "nose_width",
            "nose_tip_projection",     # how far the nose tip stands in front of the eye/mouth-corner plane
            "nose_to_chin",
        ],
    },
}
ACTIVE_PROFILE = "face"

# --------------------------------------------------------------------------
# Scan quality checks (rule-based). Thresholds are TUNE.
# --------------------------------------------------------------------------
QUALITY = {
    # Holes (src/ai/quality.py). hole fraction = area of the holes / (mesh area + holes). The mesh
    # area includes the neck and shoulders, so the limits look small: on a ~200,000 mm2 bust 0.002 is
    # one hole about 22 mm across (about the size of a test bump), and 0.02 is one about 70 mm across
    # (a whole cheek missing).
    "max_hole_fraction_warn": 0.002,
    "max_hole_fraction_fail": 0.02,
    # The biggest opening is where the scan ENDS (under the bust, or around a front-only face
    # scan), not a hole, if it is at least this wide (diameter of a circle with the same area; the
    # border length is no use, a jagged border is much longer than a smooth one). 95 mm is narrower
    # than any neck. shortcut: a single hole wider than that in an otherwise closed mesh is taken
    # for the scan edge; upgrade to a position-based rule if that ever happens.
    "scan_edge_min_diameter_mm": 95.0,
    # Noise: roughness = median distance of a vertex from the average of its neighbours, along the
    # surface normal. Measured on both heads: 0.04-0.06 mm clean, and 0.74 x the per-vertex noise
    # once noise is added (0.23 at 0.3 mm, 0.45 at 0.6, 0.74 at 1.0). Warn above the 0.3 mm noise the
    # validation harness assumed (its noise floor no longer applies); fail at about 1 mm of noise,
    # where 1 mm changes drown.
    "max_roughness_mm_warn": 0.3,
    "max_roughness_mm_fail": 0.75,
    "roughness_per_noise_mm": 0.74,
    "max_alignment_rmse_mm_warn": 1.0,
    "max_alignment_rmse_mm_fail": 2.5,       # also the limit of the alarm inside icp_align
    # Point density. Changes are found after averaging over the 30 nearest vertices, a patch of
    # radius ~3.1 x the spacing: 9 mm at 3 mm spacing (fine for a 20 mm bump), 19 mm at 6 mm
    # (the bump itself is averaged away). Prepared meshes have 2.3-2.8 mm. Below the minimum
    # nothing is wrong with the scan, it is just not decimated (slow).
    "min_vertex_spacing_mm": 0.3,
    "max_vertex_spacing_mm_warn": 3.0,
    "max_vertex_spacing_mm_fail": 6.0,
}

# --------------------------------------------------------------------------
# Report writer (no paid APIs)
# --------------------------------------------------------------------------
REPORT = {
    "use_local_llm": True,                  # falls back to template text if False/unavailable
    # "gemini" tries Google's free-tier API first, then the local Ollama models below; "ollama" is local only.
    # Only the computed numbers (text) are sent, never meshes or images. The key is read from the
    # environment variable named below, never stored in the repo. Free tiers may log/train on prompts.
    "llm_provider": "gemini",
    # gemini-2.5-* return 404 for new accounts (Nov 2026); the bigger 3.x flash models gave 503 (overloaded)
    # on the free tier, the lite model answered. Any failure falls back to the local models.
    "gemini_model": "gemini-3.5-flash-lite",
    "gemini_key_env": "GEMINI_API_KEY",
    "ollama_host": "http://localhost:11434",
    "llm_model": "qwen2.5:3b",              # 4 GB VRAM: stay at ~3B parameters
    "llm_fallback_model": "qwen2.5:1.5b",
    "max_paragraph_sentences": 3,
    # Ask the report (src/ai/ask.py): "What is wrong with this scan?" needs one sentence per problem (three warnings
    # plus a summary is already 4). The length is not what keeps answers honest: the number and claim checks are (the
    # real 6-sentence answer that led to this also called two warned checks "within the warn threshold").
    "ask_max_sentences": 5,
    "require_numbers_match": True,          # reject LLM text with numbers not in the results
    "llm_timeout_s": 60,
    # LLM text containing any of these (as part of a word) is discarded: the report describes, it
    # never diagnoses or explains a cause.
    "banned_words": ("diagnos", "disease", "tumor", "tumour", "cancer", "infect", "treat", "patholog",
                     "medical condition", "caused by"),
    # A change is described as "near <site>" if it is within this distance of one of the named face
    # sites (cheeks, chin, top of head); 40 mm = two test-bump radii.
    "site_reach_mm": 40.0,
    # "Ask the report" (src/ai/ask.py): a question starting with any of these words is about health, causes or
    # advice and gets a fixed reply instead of an answer. Word beginnings: "worr" catches worry and worried.
    "ask_refuse_words": ("doctor", "dangerous", "harm", "health", "sick", "illness", "disease", "worr", "cause",
                         "treat", "medic", "normal", "cancer", "tumo", "should i", "what to do", "diagnos"),
    "disclaimer": (
        "This report is produced by a student visualization prototype. "
        "It is not a medical device and must not be used for diagnosis."
    ),
}

# ----------------------------------------------------------------------------
# Demo viewer (milestone 6, src/viewer/demo.py)
# ----------------------------------------------------------------------------
VIEWER = {
    "window_px": (1280, 960),
    "plain_rgb": (0.78, 0.78, 0.78),        # the two scans without a heatmap (keys 2 and 3)
    # Balls on the strongest outward / inward change. Yellow and green because neither is a color of
    # the heatmap (blue-white-red), so a ball never disappears into the patch it marks.
    "marker_radius_mm": 4.0,                # a fifth of the 20 mm test-bump radius: visible, hides little
    "marker_rgb": {"outward": (1.0, 0.85, 0.0), "inward": (0.1, 0.75, 0.2)},
}

# ----------------------------------------------------------------------------
# Desktop UI (src/ui/app.py, Tkinter: part of Python, nothing to install)
# ----------------------------------------------------------------------------
UI = {
    "window": (1320, 860),                  # size in pixels at 100% display scaling; scaled and fitted to the screen
    "font": "Segoe UI", "mono_font": "Consolas",
    # Colours: the dark navy / violet look of the presentation (presentation/build_deck.js THEME).
    # The three verdict colours fill the banner and are those of the PDF report (src/ai/report.py VERDICT_COLOR);
    # as TEXT on the dark page they are too dark to read, so the table uses the lighter *_text versions.
    "colors": {"pass": "#1b9e77", "warn": "#e8710a", "fail": "#c0392b",
               "pass_text": "#34d399", "warn_text": "#fb923c", "fail_text": "#f87171",
               "page": "#050e33", "card": "#0c1f66", "line": "#2f4bd6",
               "text": "#ffffff", "muted": "#c4b5fd", "disabled": "#6b6f9a",
               "accent": "#7c5cfa", "accent_hover": "#9b7dff",
               "above": "#38bdf8",          # a change above the noise floor
               "unknown": "#fbbf24"},       # no noise floor measured yet: neither above nor within
    "job_timeout_s": 900,                   # a comparison that runs longer than this is stopped
    "history_llm_default": False,           # the trend paragraph passed a false claim once: opt-in
}

# ----------------------------------------------------------------------------
# History tracker (milestone 7, src/ai/history.py)
# ----------------------------------------------------------------------------
HISTORY = {
    "dir": DATA_DIR / "history",            # inside data/: git-ignored, the records are biometric data
    "db_file": "history.db",                # the SQLite database in that folder (src/ai/history_store.py)
    # --demo: a swelling growing over four simulated visits. Starts at 0 (noise only) and uses the
    # heights the validation harness found reliably (2 mm and up) plus the borderline 1 mm.
    "demo_bumps_mm": (0.0, 1.0, 2.0, 3.0),
    "demo_days_between": 30,
    # Time-lapse (src/viewer/timelapse.py). Each saved comparison also keeps its smoothed change field on the
    # FIRST scan's points (data/history/fields/<person>/), so every visit is drawn on the same surface.
    "fields_dir": "fields",
    # a first-scan point further than this from the second scan has no counterpart there (a hole, the open
    # back of the head): drawn gray, not given the value of some distant point. Two vertex spacings (~2.5 mm).
    "field_max_gap_mm": 5.0,
    "timelapse_frame_s": 1.2,               # how long each visit stays on screen
    "timelapse_points": 40000,              # points drawn per view (all of them make a 10 MB GIF)
}

# ----------------------------------------------------------------------------
# Identity check (milestone 7a, src/ai/identity.py)
# ----------------------------------------------------------------------------
IDENTITY = {
    # ArcFace ResNet-50 (174 MB), taken from InsightFace's buffalo_l.zip (289 MB) and put by hand into
    # models/ (git-ignored). Licence: InsightFace's pretrained models are for non-commercial research only.
    "model": MODELS_DIR / "w600k_r50.onnx",
    "model_url": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
    "model_sha256": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
    # Below this cosine similarity the report warns that the scans may show different people.
    # Measured on the three prepared heads (untextured renders): the same head re-scanned with simulated
    # noise, motion and a 3 mm cheek change scored 0.82-0.94 (15 pairs); different heads scored 0.04-0.55
    # (108 pairs). 0.68 is the middle of that gap. On photos different people score below ~0.3: renders
    # without skin texture look much more alike, so the margin is small. Three heads only. TUNE.
    "min_similarity": 0.68,
}

# ----------------------------------------------------------------------------
# Anomaly detector (milestone 7b, src/ai/anomaly.py)
# ----------------------------------------------------------------------------
ANOMALY = {
    # A patch is a small square "picture" of the signed-distance map around one point of the head,
    # laid on the surface: `cells` x `cells` pixels over +-patch_radius_mm. 15 mm is smaller than the
    # 20 mm test bump (so a bump fills a patch) and 6 mm pixels hold 2-7 vertices on the three heads
    # (vertex spacing 2.3-3.9 mm), enough to average single-vertex noise. TUNE.
    "patch_radius_mm": 15.0,
    "cells": 5,
    "max_neighbours": 400,          # vertices looked at per patch (a dense mesh has ~260 in reach)
    "centres_per_head": 4000,       # patches per scan, spread over the head: a few mm apart
    # The autoencoder: 25 numbers -> 16 -> 4 -> 16 -> 25. The narrow middle (4) is the point: it can
    # only pass on a few smooth patterns, so whatever it was not trained on comes back wrong.
    "hidden": 16,
    "bottleneck": 4,
    "epochs": 30,
    "batch_size": 512,
    "learning_rate": 1e-3,
    # Simulated scans per head (same noise and motion as SYNTHETIC):
    "calibration_scans": 20,        # no change: training data, and they set this head's alarm limits
    "false_alarm_scans": 20,        # no change, never seen before: how often does each method cry wolf?
    "random_seed": 7,
    # With many heads (--hutubs: 58) one network per head would train 58 times on ~4.6 million
    # patches, about a day on the CPU. Instead the heads are split into `folds` groups (each head is
    # still judged by a network that never saw it) and every network trains on at most
    # `max_training_patches`, taken evenly from all its training heads. 160,000 is what a network
    # trained on with three heads (2 x 80,000), so only the VARIETY of heads changes, not the amount.
    # With three heads both settings change nothing: it is leave-one-out on all patches, as before.
    "folds": 5,
    "max_training_patches": 160_000,
}

# ----------------------------------------------------------------------------
# Small classifier shared by the two learned extensions below (src/ai/classifier.py)
# ----------------------------------------------------------------------------
CLASSIFIER = {
    # features -> 8 -> classes. Tiny on purpose: there are 3-5 features and a few hundred simulated
    # scans, a bigger network would only memorise them. TUNE (one setting was run, none was tuned).
    "hidden": 8,
    "epochs": 300,
    "learning_rate": 0.01,
    "random_seed": 7,
}

# ----------------------------------------------------------------------------
# Learned scan quality checker, compared with the rules (src/ai/quality_learned.py)
# ----------------------------------------------------------------------------
QUALITY_LEARNED = {
    "scans_per_head": 60,
    # Simulated defects of one scan: per-vertex noise drawn from this range, and (in `hole_share` of
    # the scans) one round hole with a diameter from `hole_mm`.
    "noise_mm": (0.1, 1.0),
    "hole_mm": (5.0, 60.0),
    "hole_share": 0.5,
    # The "truth" a scan is labelled with. A scan is usable when its noise is at most what the
    # validation assumed plus a third (0.3 -> 0.4 mm) and no hole is wider than 22 mm (the hole at
    # which the holes rule starts to warn on a ~200,000 mm2 bust, see QUALITY).
    # These are the same two ideas QUALITY's warn limits were derived from, so the comparison is
    # partly circular: the rules are judged against the reasoning that made them. Said in the README.
    "usable_noise_mm": 0.4,
    "usable_hole_mm": 22.0,
    "random_seed": 7,
}

# ----------------------------------------------------------------------------
# Change-type classifier (src/ai/change_type.py): what SHAPE does a change have?
# ----------------------------------------------------------------------------
CHANGE_TYPE = {
    "scans_per_class": 20,
    "calibration_scans": 10,            # no-change scans that set the head's noise floor
    "height_mm": (2.0, 5.0),            # from 2 mm: a 1 mm change is at the noise floor (milestone 3)
    "broad_radius_mm": 50.0,            # a "broad" change; a "local" one has SYNTHETIC bump_radius_mm (20)
    "tilt_deg": (0.5, 1.5),             # leftover misalignment: 0.7-2 mm at 80 mm from the head centre
    # The hand rule the classifier is compared with, set from geometry BEFORE any result was seen:
    #   strongest change within the noise floor                      -> no change
    #   an opposite change at least `rule_opposite` x as strong      -> leftover misalignment
    #     (a tilt pushes one side out and the other in; one bump does not)
    #   the changed area spreads more than `rule_spread_mm`          -> broad, else local
    #     (the part of a cosine bump above half its height has radius R/2: its RMS distance from
    #     the peak is ~7 mm for R = 20 and ~18 mm for R = 50; 12 is in between)
    "rule_opposite": 0.5,
    "rule_spread_mm": 12.0,
    "random_seed": 7,
}

# ----------------------------------------------------------------------------
# Confidence map (src/ai/confidence.py): how sure is the change map? Optional (report --confidence, a box in the
# window): each re-run costs one alignment and one distance map, so it makes a comparison slower.
# ----------------------------------------------------------------------------
CONFIDENCE = {
    # re-runs of the alignment + distance map (about 0.2 s each on head_mm on this laptop). Their spread is what is used, and a
    # spread from 10 values is itself uncertain by about a quarter; from 30 by about an eighth.
    "runs": 30,
    # Each re-run first adds a fresh draw of simulated scanner noise (the size and kind the noise floor was measured
    # with) and turns/moves the second scan a little, so the alignment starts from a different pose and must find
    # the line-up again. Small: a nudge ICP always recovers from (tested to 20 degrees), not a new random pose.
    "nudge_rotation_deg": 2.0,
    "nudge_shift_mm": 2.0,
    # "likely between": where a REPEAT scan of the same face would read, 9 times out of 10. A repeat scan differs
    # from this one by two draws of noise (this scan's and its own), so the range is the reading +- 1.645 x sqrt(2)
    # x the spread of the re-runs. A first version used the re-runs' own 5th-95th percentile: fresh simulated
    # scans then fell inside only 5 of 10 times, because it left out that this scan's reading is itself one draw.
    "likely": 0.90,
    "random_seed": 11,
    # map colours: clearly out / clearly in / possibly changed / within the noise
    "colors": {"out": "#b2182b", "in": "#2166ac", "possible": "#f4a261", "within": "#d9d9d9"},
}

# ----------------------------------------------------------------------------
# Noise-kind detector (src/ai/noise_kind.py): is the noise of a comparison smooth or independent?
# ----------------------------------------------------------------------------
NOISE_KIND = {
    "scans_per_head": 80,               # half independent, half smooth noise
    "noise_mm": (0.1, 1.0),             # per-point noise drawn from this range (the noise sweep's range)
    "bump_share": 0.5,                  # share of scans that also carry a real 2-5 mm change, so a change
    "height_mm": (2.0, 5.0),            # does not pass for noise
    # The hand rule, set from geometry BEFORE any result was seen: averaging over 30 points shrinks the spread
    # of independent noise to 1/sqrt(30) = 0.18 of itself and leaves smooth noise (already an average over
    # such a patch) at about 0.9. Halfway between on a log scale (sqrt(0.18 x 0.9)) is 0.4.
    "rule_smoothness": 0.4,
    "random_seed": 7,
    # The network trained on every data/*_mm.ply head by src.viewer.noise_kind_figure; without it the report
    # uses the hand rule (and says so). Our own file, a few KB, git-ignored like every model file.
    "model": MODELS_DIR / "noise_kind.pt",
}
