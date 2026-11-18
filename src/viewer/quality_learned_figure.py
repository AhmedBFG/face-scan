"""Result figure of the learned quality checker: a small network against the hand-set rules.

    face3d\\Scripts\\python.exe -m src.viewer.quality_learned_figure          # every data\\*_mm.ply, ~5 min
    face3d\\Scripts\\python.exe -m src.viewer.quality_learned_figure --hutubs --scans 20   # 58 heads, ~1 h

Each head is judged by a network trained on simulated scans of the OTHER heads only
(src/ai/quality_learned.py). With --hutubs our heads and the HUTUBS heads are summed into two bars.
Output: results/quality_learned/ (results/quality_learned_hutubs/ with --hutubs), m8_quality.png and
summary.json (per head). CPU only.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.ai import quality_learned
from src.viewer import plotting as P
from src.viewer.runs import by_panel, load_target, mesh_paths, panel_labels

COLORS = {"rules": P.TEAL, "learned": P.ORANGE}
LABELS = {"rules": "rules (holes and noise checks)", "learned": "small network"}


def combine(rows):
    """One result summed over several heads (same keys as quality_learned.leave_one_out gives a head)."""
    out = {"n": sum(r["n"] for r in rows), "not_usable": sum(r["not_usable"] for r in rows)}
    for method in COLORS:
        out[method] = {k: sum(r[method][k] for r in rows) for k in ("correct", "missed")}
    return out


def draw(results, png):
    names = list(results)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.76, bottom=0.2)
    for k, method in enumerate(COLORS):
        share = [100.0 * results[n][method]["correct"] / results[n]["n"] for n in names]
        bars = ax.bar(x + (k - 0.5) * 0.38, share, 0.38, color=COLORS[method], label=LABELS[method])
        ax.bar_label(bars, [f"{results[n][method]['correct']}/{results[n]['n']}\n"
                            f"missed {results[n][method]['missed']}" for n in names], fontsize=8.5)
    ax.set_xticks(x, [f"{n.removesuffix('_mm')}\n({results[n]['not_usable']} of {results[n]['n']} not usable)" for n in names])
    ax.set_ylabel("scans judged correctly (%)")
    ax.set_ylim(0, 125)
    ax.legend(fontsize=9, loc="upper right")
    P.figure_header(fig, "Scan quality: a small network against the rules",
                    "Usable or not? 'missed' = a scan that is not usable but was called usable.")
    P.figure_footer(fig, "SIMULATED defects (noise, one round hole). The truth follows the rules' own reasoning.")
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png


def main():
    ap = argparse.ArgumentParser(description="Compare the learned quality checker with the rules.")
    ap.add_argument("meshes", nargs="*", help="prepared meshes, at least two (default: every data/*_mm.ply)")
    ap.add_argument("--hutubs", action="store_true", help="add the prepared HUTUBS heads (config.HUTUBS_DIR)")
    ap.add_argument("--scans", type=int, help="simulated scans per head (default: config.QUALITY_LEARNED)")
    args = ap.parse_args()
    paths = mesh_paths(args.meshes, args.hutubs)
    if len(paths) < 2:
        raise SystemExit("needs at least two prepared meshes: the network is judged on a head it was not trained on")
    heads = {}
    for path in paths:
        print("simulating scans of", path.name)
        heads[path.stem] = quality_learned.simulate(load_target(path)[0], n=args.scans)
    results = quality_learned.leave_one_out(heads)
    panels = by_panel(results, panel_labels(paths), combine)
    for name, r in panels.items():
        print(f"{name}: {r['not_usable']} of {r['n']} scans not usable; " + "; ".join(
            f"{m} {r[m]['correct']}/{r['n']} correct, {r[m]['missed']} missed" for m in COLORS))
    out = config.RESULTS_DIR / ("quality_learned_hutubs" if args.hutubs else "quality_learned")
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(config.QUALITY_LEARNED, scans_per_head=args.scans or config.QUALITY_LEARNED["scans_per_head"])
    (out / "summary.json").write_text(json.dumps({"settings": settings, "results": results, "panels": panels},
                                                 indent=2))
    print("saved", draw(panels, out / "m8_quality.png"))


if __name__ == "__main__":
    main()
