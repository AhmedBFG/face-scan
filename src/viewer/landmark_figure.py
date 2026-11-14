"""Milestone 4 figure: face landmark distances and how far to trust them. Run for ANY prepared mesh:

    face3d\\Scripts\\python.exe -m src.viewer.landmark_figure                       # head_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.landmark_figure data\\female_head_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.landmark_figure data\\x_mm.ply --quick   # fast check

Needs models/face_landmarker.task (see README, milestone 4). Output in results/<mesh name>/:
m4_landmarks.png and the "landmarks" section of summary.json (picked up by compare_meshes).
The figure shows a face, so results/ is git-ignored by default.
"""

import argparse
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.metrics.landmarks import LandmarkDetector, landmark_metrics
from src.synthetic.landmark_harness import landmark_repeatability, mouth_stretch_check
from src.viewer import plotting as P
from src.viewer.runs import load_target, out_dir_for, scale_of, update_summary

NICE = {"inter_ocular_distance": "outer eye corners", "mouth_width": "mouth width",
        "nose_width": "nose width", "nose_tip_projection": "nose tip sticks out",
        "nose_to_chin": "nose tip to chin"}
LABEL_AT = {"nose_to_chin": 0.75}    # where along its line the mm label sits (default: the middle)
LINES = {"inter_ocular_distance": ("eye_outer_right", "eye_outer_left"), "mouth_width": ("mouth_right", "mouth_left"),
         "nose_width": ("nose_wing_right", "nose_wing_left"), "nose_to_chin": ("nose_tip", "chin")}
GOOD, BAD = "#1b9e77", "#c0392b"


def run(mesh_arg=None, out_dir=None, quick=False):
    """Detect landmarks, measure the jitter and the response to a known change, save figure + summary."""
    mesh, path = load_target(mesh_arg)
    out = out_dir_for(path, out_dir)
    detector = LandmarkDetector()
    lm = detector.detect(mesh)
    ref = landmark_metrics(lm.points)
    rep = landmark_repeatability(detector, mesh, n_repeats=6 if quick else None)
    stretch = mouth_stretch_check(detector, mesh, repeats=2 if quick else None)
    detector.close()
    metrics = list(ref)
    floor, usable = rep["noise_floor_mm"], rep["usable"]
    n_total = rep["n_ok"] + rep["failures"]
    scale = scale_of(path)
    limit = config.LANDMARKS["harness"]["max_usable_noise_mm"]
    shifts = sorted(stretch)
    response = float(np.mean([stretch[s]["response_fraction"] for s in shifts]))

    fig = plt.figure(figsize=(16, 11.8))
    outer = fig.add_gridspec(2, 1, left=0.04, right=0.985, top=0.855, bottom=0.075, hspace=0.3,
                             height_ratios=[1.15, 1])
    top = outer[0].subgridspec(1, 3, wspace=0.3)
    bottom = outer[1].subgridspec(1, 3, wspace=0.05)
    axPic, axVal, axChg = (fig.add_subplot(top[0, i]) for i in range(3))
    axWhat, axJit, axMean = (fig.add_subplot(bottom[0, i]) for i in range(3))
    P.figure_header(fig, "Step 4: measuring the face with landmarks",
                    "Landmarks are named points on a face. Their distances describe its shape, but each point is a "
                    "guess - so we measure how much they jitter.")

    # 1: the picture the program looked at, with the points it found and the distances it measured
    px = lm.pixels
    pad = 40
    x0, x1 = px[:, 0].min() - pad, px[:, 0].max() + pad
    y0, y1 = px[:, 1].min() - pad, px[:, 1].max() + pad
    axPic.imshow(lm.view.image)
    axPic.scatter(px[:, 0], px[:, 1], s=2, color="white", alpha=0.5)
    for m, (a, b) in LINES.items():
        ia, ib = (config.PROFILES["face"]["landmarks"]["indices"][k] for k in (a, b))
        col = GOOD if usable[m] else BAD
        axPic.plot([px[ia, 0], px[ib, 0]], [px[ia, 1], px[ib, 1]], color=col, lw=2.2,
                   ls="-" if usable[m] else "--")
        t = LABEL_AT.get(m, 0.5)
        axPic.text(px[ia, 0] + t * (px[ib, 0] - px[ia, 0]), px[ia, 1] + t * (px[ib, 1] - px[ia, 1]) - 7,
                   f"{ref[m]:.0f} mm", color="white",
                   fontsize=9, fontweight="bold", ha="center",
                   bbox=dict(boxstyle="round,pad=0.15", fc=col, ec="none", alpha=0.9))
    axPic.set_xlim(x0, x1)
    axPic.set_ylim(y1, y0)
    axPic.axis("off")
    P.panel_title(axPic, "1", "What the program measured: a front view of the scan")

    # 2: values with their jitter
    ypos = np.arange(len(metrics))[::-1]
    for y, m in zip(ypos, metrics):
        col = GOOD if usable[m] else BAD
        axVal.errorbar(rep["mean"][m], y, xerr=floor[m], fmt="o", color=col, capsize=5, lw=2.2, ms=7)
        axVal.text(rep["mean"][m], y + 0.28, f"{rep['mean'][m]:.1f} mm  (jitter up to ±{floor[m]:.1f})", ha="center",
                   fontsize=9, color=col)
    axVal.set_yticks(ypos)
    axVal.set_yticklabels([NICE[m] for m in metrics], fontsize=10)
    axVal.set_ylim(-0.7, len(metrics) - 0.3)
    axVal.set_xlim(0, 105)                 # room for the value labels left and right of the dots
    axVal.set_xlabel("millimetres (bar = how far the value wandered over repeated scans)", fontsize=10)
    axVal.grid(True, axis="x", color="0.9")
    axVal.set_axisbelow(True)
    for side in ("top", "right"):
        axVal.spines[side].set_visible(False)
    P.panel_title(axVal, "2", "The five distances and how much each one jitters")

    # 3: does the mouth width follow a known widening?
    xs = np.arange(len(shifts))
    exp = [stretch[s]["expected_change_mm"] for s in shifts]
    got = [stretch[s]["mouth_width_change_mm"] for s in shifts]
    axChg.bar(xs - 0.2, exp, 0.38, color="0.75", label="real widening we added")
    axChg.bar(xs + 0.2, got, 0.38, color=P.TEAL, label="widening the landmarks reported")
    axChg.set_xticks(xs)
    axChg.set_xticklabels([f"{2 * s:g} mm" for s in shifts])
    axChg.set_xlabel("how much we widened the mouth (mm)", fontsize=10)
    axChg.set_ylabel("change in the measured mouth width (mm)", fontsize=10)
    axChg.legend(frameon=False, fontsize=9, loc="upper left")
    axChg.grid(True, axis="y", color="0.9")
    axChg.set_axisbelow(True)
    for side in ("top", "right"):
        axChg.spines[side].set_visible(False)
    P.panel_title(axChg, "3", "Do the landmarks follow a real change?")

    P.text_panel(fig, axWhat, "What you are looking at", [
        "The scan is drawn like a photo and a face-detection model (running on this computer, nothing is "
        "uploaded) places 478 points on it. The eight we use are put back onto the 3D surface exactly, so the "
        "distances are real millimetres.",
        "Why measure the jitter? The model gives its best guess of where the eye or mouth corner is, not a "
        "measurement. Scanning the same face twice never gives exactly the same points.",
    ])
    lines = []
    for m in metrics:
        lines.append(f"{'OK ' if usable[m] else 'NOT USABLE '} {NICE[m]}: up to ±{floor[m]:.1f} mm")
    P.text_panel(fig, axJit, "How much each distance jitters", [
        (f"Same face, {n_total} simulated scans (motion + {config.SYNTHETIC['sensor_noise_mm']:g} mm noise); "
         f"{rep['failures']} of them lost the face.", dict(color="0.35")),
        *[(ln, dict(bold=True, color=GOOD if usable[m] else BAD)) for ln, m in zip(lines, metrics)],
        f"A distance is usable only if it jitters by at most {limit:g} mm.",
    ])
    n_ok = sum(usable.values())
    P.text_panel(fig, axMean, "What this means", [
        (f"{n_ok} of {len(metrics)} distances are usable on this mesh.", dict(bold=True, color=P.TEAL)),
        f"The landmarks followed only about {response * 100:.0f}% of a real widening of the mouth (panel 3): "
        "they under-state real change, because the model pulls its guess toward a typical face. Differences "
        "between two scans must be larger than the jitter before they count.",
        ("Limits: noise is simulated; the same mesh is both scans; closed eyes and a beard make detection "
         "harder. The surface heatmap (steps 2-3) stays the main tool; landmarks only describe shape."
         + (f" Millimetre sizes rely on an estimated model scale (x{scale:g})." if scale != 1.0 else ""),
         dict(color="0.35")),
    ])
    P.figure_footer(fig, f"Mesh: {path.name}   |   model sha256 {config.LANDMARKS['model_sha256'][:12]}...")
    png = out / "m4_landmarks.png"
    fig.savefig(png, dpi=130)
    plt.close(fig)

    summary = {
        "model_sha256": config.LANDMARKS["model_sha256"],
        "reference_mm": {m: round(v, 2) for m, v in ref.items()},
        "mean_mm": {m: round(v, 2) for m, v in rep["mean"].items()},
        "std_mm": {m: round(v, 2) for m, v in rep["std_mm"].items()},
        "noise_floor_mm": {m: round(v, 2) for m, v in floor.items()},
        "usable": usable,
        "n_usable": n_ok,
        "worst_noise_mm": round(max(floor.values()), 2),
        "scans_ok": rep["n_ok"], "scans_failed": rep["failures"],
        "mouth_stretch": {f"{s:g}": {k: (round(v, 3) if isinstance(v, float) else
                                          {a: round(b, 3) for a, b in v.items()})
                                    for k, v in stretch[s].items()} for s in shifts},
        "mean_response_fraction": round(response, 3),
        "quick_run": bool(quick),
        "figure": str(png),
    }
    update_summary(out, path, mesh, "landmarks", summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description="Landmark distances figure for any prepared mesh.")
    ap.add_argument("mesh", nargs="?", help="prepared mesh (default: config.DEFAULT_MESH)")
    ap.add_argument("--out-dir", help="output folder (default: results/<mesh name>/)")
    ap.add_argument("--quick", action="store_true", help="6 repeats and 2 stretch scans instead of the full run")
    args = ap.parse_args()
    t0 = time.time()
    s = run(args.mesh, args.out_dir, quick=args.quick)
    print(f"done in {time.time() - t0:.0f} s; saved {s['figure']}")
    for m, v in s["reference_mm"].items():
        print(f"  {m:22s} {v:6.1f} mm | noise floor {s['noise_floor_mm'][m]:5.2f} mm | "
              f"{'usable' if s['usable'][m] else 'NOT usable'}")
    print(f"  scans ok/failed: {s['scans_ok']}/{s['scans_failed']} | mean response to a real mouth widening: "
          f"{s['mean_response_fraction'] * 100:.0f}%")


if __name__ == "__main__":
    main()
