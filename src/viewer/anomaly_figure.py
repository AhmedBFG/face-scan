"""Result figure of the anomaly detector (milestone 7b): autoencoder against the baseline.

    face3d\\Scripts\\python.exe -m src.viewer.anomaly_figure                # every data\\*_mm.ply, 1-2 min
    face3d\\Scripts\\python.exe -m src.viewer.anomaly_figure a_mm.ply b_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.anomaly_figure --hutubs       # + 55 HUTUBS heads, ~30 min, ~4 GB

For every head the autoencoder is trained on the no-change scans of the OTHER heads and then both
methods look for the same simulated bumps (src/ai/anomaly.py). One panel per head: how many of the
bumps of each height were found; with --hutubs one panel for our heads and one for the HUTUBS heads,
summed. Output: results/anomaly/ (results/anomaly_hutubs/ with --hutubs), m7_anomaly.png and
summary.json (per head).
CPU only (a few seconds of training); it does not use the GPU.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.ai import anomaly
from src.viewer import plotting as P
from src.viewer.runs import by_panel, load_target, mesh_paths, panel_labels

COLORS = {"baseline": P.TEAL, "autoencoder": P.ORANGE, "autoencoder_smoothed": "0.45"}
LABELS = {"baseline": "baseline (smoothed distance above the noise floor)", "autoencoder": "autoencoder on the raw map",
          "autoencoder_smoothed": "autoencoder on the smoothed map (second experiment)"}


def combine(rows):
    """One result summed over several heads (same keys as anomaly.evaluate, without the limits)."""
    first = rows[0]
    return {"false_alarm_scans": sum(r["false_alarm_scans"] for r in rows),
            "false_alarms": {m: sum(r["false_alarms"][m] for r in rows) for m in first["false_alarms"]},
            "per_height": {h: {k: sum(r["per_height"][h][k] for r in rows) for k in c}
                           for h, c in first["per_height"].items()}}


def draw(results, png, n_heads=None):
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 5.6), sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.27, wspace=0.08)
    for ax, (name, r) in zip(axes[0], results.items()):
        heights = list(r["per_height"])
        x = np.arange(len(heights))
        width = 0.84 / len(COLORS)
        for k, method in enumerate(COLORS):
            share = [100.0 * r["per_height"][h][method] / r["per_height"][h]["n"] for h in heights]
            bars = ax.bar(x + (k - (len(COLORS) - 1) / 2) * width, share, width, color=COLORS[method], label=LABELS[method])
            ax.bar_label(bars, [str(r["per_height"][h][method]) for h in heights], fontsize=8.5)
        fa, n = r["false_alarms"], r["false_alarm_scans"]
        ax.set_title(f"{name.removesuffix('_mm')}  (bars: bumps found of {r['per_height'][heights[0]]['n']})\n"
                     f"false alarms in {n} no-change scans:\n"
                     f"baseline {fa['baseline']}, raw {fa['autoencoder']}, smoothed {fa['autoencoder_smoothed']}",
                     fontsize=10)
        ax.set_xticks(x, [f"{h} mm" for h in heights])
        ax.set_xlabel("height of the simulated bump")
        ax.set_ylim(0, 112)
    axes[0][0].set_ylabel("bumps found (%)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), fontsize=9, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, 0.04))
    P.figure_header(fig, "Anomaly detector: autoencoder against the simple baseline",
                    "Each head is judged by a network trained on the other heads only. Same simulated scans, "
                    "same rule for the alarm limit.")
    P.figure_footer(fig, f"SIMULATED scans (noise, motion, round bumps) on {n_heads or len(results)} heads; "
                         "no real change was measured.")
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png


def main():
    ap = argparse.ArgumentParser(description="Compare the autoencoder anomaly detector with the baseline.")
    ap.add_argument("meshes", nargs="*", help="prepared meshes, at least two (default: every data/*_mm.ply)")
    ap.add_argument("--hutubs", action="store_true", help="add the prepared HUTUBS heads (config.HUTUBS_DIR)")
    args = ap.parse_args()
    paths = mesh_paths(args.meshes, args.hutubs)
    if len(paths) < 2:
        raise SystemExit("needs at least two prepared meshes: the network is judged on a head it was not trained on")
    heads = []
    for path in paths:
        print("simulating scans of", path.name)
        heads.append(anomaly.simulate(path.stem, load_target(path)[0]))
    results = anomaly.leave_one_out(heads)
    # second experiment: the same scans, the network sees the smoothed map (anomaly.smoothed)
    second = anomaly.leave_one_out([anomaly.smoothed(h) for h in heads])

    for name, r in results.items():
        r["false_alarms"]["autoencoder_smoothed"] = second[name]["false_alarms"]["autoencoder"]
        for h, c in r["per_height"].items():
            c["autoencoder_smoothed"] = second[name]["per_height"][h]["autoencoder"]
    panels = by_panel(results, panel_labels(paths), combine)

    for name, r in panels.items():
        fa = r["false_alarms"]
        print(f"{name}: false alarms in {r['false_alarm_scans']} scans: baseline {fa['baseline']}, "
              f"autoencoder {fa['autoencoder']}, on the smoothed map {fa['autoencoder_smoothed']}")
        for h, c in r["per_height"].items():
            print(f"  {h} mm: baseline {c['baseline']}/{c['n']}, autoencoder {c['autoencoder']}/{c['n']}, "
                  f"on the smoothed map {c['autoencoder_smoothed']}/{c['n']}")
    out = config.RESULTS_DIR / ("anomaly_hutubs" if args.hutubs else "anomaly")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"settings": config.ANOMALY, "results": results, "panels": panels},
                                                 indent=2, default=int))
    print("saved", draw(panels, out / "m7_anomaly.png", n_heads=len(results)))


if __name__ == "__main__":
    main()
