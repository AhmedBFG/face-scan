"""Result figure of the change-type classifier: a small network against a hand rule.

    face3d\\Scripts\\python.exe -m src.viewer.change_type_figure             # every data\\*_mm.ply, ~1 min
    face3d\\Scripts\\python.exe -m src.viewer.change_type_figure --hutubs    # + 55 HUTUBS heads, ~15 min

Each head is labelled by a network trained on simulated scans of the OTHER heads only
(src/ai/change_type.py). The two tables count, over all heads, which label each kind of simulated
scan was given; the titles split the score per head (with --hutubs: our heads and the HUTUBS heads).
Output: results/change_type/ (results/change_type_hutubs/ with --hutubs), m8_change_type.png and
summary.json. CPU only.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.ai import change_type
from src.viewer import plotting as P
from src.viewer.runs import by_panel, load_target, mesh_paths, panel_labels

TITLES = {"rule": "hand rule", "learned": "small network"}


def draw(results, png, labels=None):
    short = [c.replace("leftover ", "").replace(" change", "") for c in change_type.CLASSES]
    total = sum(r["n"] for r in results.values())
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.76, bottom=0.14, wspace=0.3)
    for ax, method in zip(axes, TITLES):
        table = sum(np.array(r["confusion"][method]) for r in results.values())
        ax.imshow(table, cmap="Blues", vmin=0, vmax=table.sum(axis=1).max())
        for i in range(len(short)):
            for j in range(len(short)):
                ax.text(j, i, str(table[i, j]), ha="center", va="center", fontsize=12,
                        color="white" if table[i, j] > 0.6 * table.sum(axis=1).max() else "black")
        ax.set_xticks(range(len(short)), short)
        ax.set_yticks(range(len(short)), short)
        ax.set_xlabel("label given")
        ax.set_ylabel("what was simulated")
        scores = by_panel(results, labels or {n: n for n in results},
                          lambda rows: (sum(r[method] for r in rows), sum(r["n"] for r in rows)))
        per_head = ", ".join(f"{g.removesuffix('_mm')} {c}/{n}" for g, (c, n) in scores.items())
        ax.set_title(f"{TITLES[method]}: {int(np.trace(table))} of {total} correct\n{per_head}", fontsize=10)
    P.figure_header(fig, "Change type: which shape does a change have?",
                    "Each head is labelled by a network trained on the other heads only. The diagonal is correct.")
    P.figure_footer(fig, f"SIMULATED scans of {len(results)} heads. The label describes a shape, never a cause.")
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png


def main():
    ap = argparse.ArgumentParser(description="Compare the change-type classifier with the hand rule.")
    ap.add_argument("meshes", nargs="*", help="prepared meshes, at least two (default: every data/*_mm.ply)")
    ap.add_argument("--hutubs", action="store_true", help="add the prepared HUTUBS heads (config.HUTUBS_DIR)")
    args = ap.parse_args()
    paths = mesh_paths(args.meshes, args.hutubs)
    if len(paths) < 2:
        raise SystemExit("needs at least two prepared meshes: the network is judged on a head it was not trained on")
    heads = {}
    for path in paths:
        print("simulating scans of", path.name)
        heads[path.stem] = change_type.simulate(load_target(path)[0])
    results = change_type.leave_one_out(heads)
    for name, r in results.items():
        print(f"{name}: hand rule {r['rule']}/{r['n']}, network {r['learned']}/{r['n']} correct")
    out = config.RESULTS_DIR / ("change_type_hutubs" if args.hutubs else "change_type")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"settings": config.CHANGE_TYPE, "classes": change_type.CLASSES,
                                                  "results": results}, indent=2))
    print("saved", draw(results, out / "m8_change_type.png", panel_labels(paths)))


if __name__ == "__main__":
    main()
