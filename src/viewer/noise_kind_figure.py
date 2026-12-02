"""Result figure of the noise-kind detector, and the network the report uses. Run from the repo root:

    face3d\\Scripts\\python.exe -m src.viewer.noise_kind_figure          # every data\\*_mm.ply, about 1 minute

1. Simulated scans of every head (src/ai/noise_kind.py simulate), each head labelled by a network trained on
   the OTHER heads only, and by the hand rule.
2. A second, harder test: every saved simulated scan session in data/sim_scans/ (own points per scan, noise on
   both scans, from several heads including HUTUBS heads), labelled by a network trained on all heads of step 1.
3. That network is saved to config.NOISE_KIND model (models/, git-ignored); from then on the report uses it.
Output: results/noise_kind/m10_noise_kind.png and summary.json. CPU only.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.ai import noise_kind as nk
from src.core.alignment import icp_align
from src.core.distance import signed_distance
from src.synthetic.harness import Harness
from src.viewer import plotting as P
from src.viewer.runs import load_target, mesh_paths

COLORS = {"independent": "#1b9e77", "smooth": "#7c5cfa"}


def sessions(model):
    """Every saved session pair (A = first, B = second scan) -> rows {name, truth, noise_mm, smoothness, rule, learned}."""
    rows = []
    for a in sorted(Path(config.SIM_SESSION["dir"]).glob("*_A.ply")):
        b, side = a.with_name(a.name.replace("_A.ply", "_B.ply")), a.with_suffix(".sim.json")
        if not (b.exists() and side.exists()):
            continue
        truth = json.loads(side.read_text())
        ref, later = load_target(a)[0], load_target(b)[0]
        try:
            later.transform(icp_align(later, ref).transform)
        except ValueError as e:     # one pair that does not line up must not stop the test or the saving of the network
            print(f"  skipped {a.stem}: {e}")
            continue
        f = nk.features(Harness(later), signed_distance(later, ref).signed_mm)
        rows.append({"name": a.stem.removesuffix("_A"), "truth": truth["noise_kind"], "noise_mm": truth["noise_mm"],
                     "smoothness": round(f[0], 3), "rule": nk.rule_label(f), "learned": model.predict([f])[0]})
    return rows


def draw(heads, results, session_rows, png):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.8))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.78, bottom=0.12, wspace=0.42)
    for h in heads.values():
        t = np.array(h["truth"])
        for kind in nk.CLASSES:
            ax.scatter(np.array(h["noise_mm"])[t == kind], h["x"][t == kind, 0], s=14, alpha=0.6, color=COLORS[kind],
                       label=f"{kind} noise" if h is next(iter(heads.values())) else None)
    ax.axhline(config.NOISE_KIND["rule_smoothness"], color="0.3", ls="--", lw=1,
               label=f"hand rule: smooth above {config.NOISE_KIND['rule_smoothness']:g}")
    ax.set(xlabel="simulated noise per point (mm)", ylabel="smoothness (spread after averaging / before)", ylim=(0, 1))
    ax.legend(fontsize=8.5, loc="lower right")
    total = sum(r["n"] for r in results.values())
    per = "per head, rule / network: " + ", ".join(f"{n.removesuffix('_mm')} {r['rule']}/{r['learned']}"
                                                    for n, r in results.items())
    ax.set_title(f"Harness scans: rule {sum(r['rule'] for r in results.values())}, network "
                 f"{sum(r['learned'] for r in results.values())} of {total} correct\n{per}", fontsize=9)
    names = []
    for k, r in enumerate(session_rows):
        ax2.scatter(r["smoothness"], k, color=COLORS[r["truth"]], s=30, zorder=3)
        marks = ("" if r["rule"] == r["truth"] else ", rule wrong") + ("" if r["learned"] == r["truth"] else ", network wrong")
        names.append(r["name"].removeprefix("sim_") + marks)
    ax2.axvline(config.NOISE_KIND["rule_smoothness"], color="0.3", ls="--", lw=1)
    n = len(session_rows)
    ax2.set(xlim=(0, 1), ylim=(-0.7, n - 0.3), xlabel="smoothness")
    ax2.set_yticks(range(n), names, fontsize=6.5)
    for tick, name in zip(ax2.get_yticklabels(), names):
        tick.set_color("#c0392b" if "wrong" in name else "0.3")
    ax2.set_title(f"Saved scan sessions (own points, noise on both scans): rule "
                  f"{sum(r['rule'] == r['truth'] for r in session_rows)}, network "
                  f"{sum(r['learned'] == r['truth'] for r in session_rows)} of {n} correct", fontsize=9)
    P.figure_header(fig, "Is the noise smooth or independent?",
                    "Smooth noise survives averaging and makes two to three times larger false changes: "
                    "a floor measured with independent noise is then too low.")
    P.figure_footer(fig, "SIMULATED scans and noise models. Green = independent, violet = smooth.")
    fig.savefig(png, dpi=130)
    plt.close(fig)


def main():
    paths = mesh_paths([])
    if len(paths) < 2:
        raise SystemExit("needs at least two prepared meshes: the network is judged on a head it was not trained on")
    heads = {}
    for p in paths:
        print("simulating scans of", p.name)
        heads[p.stem] = nk.simulate(load_target(p)[0])
    results = nk.leave_one_out(heads)
    model = nk.SmallClassifier(nk.CLASSES).fit(np.concatenate([h["x"] for h in heads.values()]),
                                              [label for h in heads.values() for label in h["truth"]])
    print("checking the saved scan sessions...")
    session_rows = sessions(model)
    out = config.RESULTS_DIR / "noise_kind"
    out.mkdir(parents=True, exist_ok=True)
    draw(heads, results, session_rows, out / "m10_noise_kind.png")
    config.NOISE_KIND["model"].parent.mkdir(parents=True, exist_ok=True)
    model.save(config.NOISE_KIND["model"])
    (out / "summary.json").write_text(json.dumps({"settings": {k: str(v) for k, v in config.NOISE_KIND.items()},
                                                  "heads": results, "sessions": session_rows}, indent=2))
    for name, r in results.items():
        print(f"{name}: rule {r['rule']}/{r['n']}, network {r['learned']}/{r['n']} correct")
    print(f"sessions: rule {sum(r['rule'] == r['truth'] for r in session_rows)}/{len(session_rows)}, network "
          f"{sum(r['learned'] == r['truth'] for r in session_rows)}/{len(session_rows)} correct")
    print("saved", out / "m10_noise_kind.png", "and the network", config.NOISE_KIND["model"])


if __name__ == "__main__":
    main()
