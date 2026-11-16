"""Result figure of the anomaly detector (milestone 7b): autoencoder against the baseline.

    face3d\\Scripts\\python.exe -m src.viewer.anomaly_figure                # every data\\*_mm.ply, 1-2 min
    face3d\\Scripts\\python.exe -m src.viewer.anomaly_figure a_mm.ply b_mm.ply

For every head the autoencoder is trained on the no-change scans of the OTHER heads and then both
methods look for the same simulated bumps (src/ai/anomaly.py). One panel per head: how many of the
bumps of each height were found. Output: results/anomaly/m7_anomaly.png and summary.json.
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
from src.viewer.runs import load_target

COLORS = {"baseline": P.TEAL, "autoencoder": P.ORANGE}
LABELS = {"baseline": "baseline (smoothed distance above the noise floor)", "autoencoder": "autoencoder"}


def draw(results, png):
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 5.6), sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.2, wspace=0.08)
    for ax, (name, r) in zip(axes[0], results.items()):
        heights = list(r["per_height"])
        x = np.arange(len(heights))
        for k, method in enumerate(COLORS):
            share = [100.0 * r["per_height"][h][method] / r["per_height"][h]["n"] for h in heights]
            bars = ax.bar(x + (k - 0.5) * 0.38, share, 0.38, color=COLORS[method], label=LABELS[method])
            ax.bar_label(bars, [f"{r['per_height'][h][method]}/{r['per_height'][h]['n']}" for h in heights], fontsize=8.5)
        fa, n = r["false_alarms"], r["false_alarm_scans"]
        ax.set_title(f"{name.removesuffix('_mm')}\nfalse alarms in {n} no-change scans: "
                     f"baseline {fa['baseline']}, autoencoder {fa['autoencoder']}", fontsize=10)
        ax.set_xticks(x, [f"{h} mm" for h in heights])
        ax.set_xlabel("height of the simulated bump")
        ax.set_ylim(0, 112)
    axes[0][0].set_ylabel("bumps found (%)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), fontsize=9, loc="upper right", bbox_to_anchor=(0.98, 0.99))
    P.figure_header(fig, "Anomaly detector: autoencoder against the simple baseline",
                    "Each head is judged by a network trained on the other heads only. Same simulated scans, "
                    "same rule for the alarm limit.")
    P.figure_footer(fig, "SIMULATED scans (noise, motion, round bumps) on three heads; no real change was measured.")
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png


def main():
    ap = argparse.ArgumentParser(description="Compare the autoencoder anomaly detector with the baseline.")
    ap.add_argument("meshes", nargs="*", help="prepared meshes, at least two (default: every data/*_mm.ply)")
    args = ap.parse_args()
    paths = [Path(m) for m in args.meshes] or sorted(config.DATA_DIR.glob("*_mm.ply"))
    if len(paths) < 2:
        raise SystemExit("needs at least two prepared meshes: the network is judged on a head it was not trained on")
    heads = []
    for path in paths:
        print("simulating scans of", path.name)
        heads.append(anomaly.simulate(path.stem, load_target(path)[0]))
    results = anomaly.leave_one_out(heads)

    for name, r in results.items():
        fa = r["false_alarms"]
        print(f"{name}: false alarms baseline {fa['baseline']}/{r['false_alarm_scans']}, "
              f"autoencoder {fa['autoencoder']}/{r['false_alarm_scans']}")
        for h, c in r["per_height"].items():
            print(f"  {h} mm: baseline {c['baseline']}/{c['n']}, autoencoder {c['autoencoder']}/{c['n']}")
    out = config.RESULTS_DIR / "anomaly"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"settings": config.ANOMALY, "results": results}, indent=2, default=int))
    print("saved", draw(results, out / "m7_anomaly.png"))


if __name__ == "__main__":
    main()
