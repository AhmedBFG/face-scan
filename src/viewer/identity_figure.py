"""Result figure of the identity check (milestone 7a): what ArcFace is shown and how it scores.

    face3d\\Scripts\\python.exe -m src.viewer.identity_figure                 # every data\\*_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.identity_figure a_mm.ply b_mm.ply

Top row: the 112x112 crop of each head that goes into the network. Bottom row: the crop of a SIMULATED
second scan of the same head (noise, head motion, +3/-2 mm on the cheeks), with its similarity to the
first. Right: the similarity between every pair of first scans (different people).
Output: results/identity.png (git-ignored: it shows faces).

The crops are the thing to look at: they must be upright with the eyes on one level, or the template
points in src/ai/identity.py are wrong. Needs the ArcFace model file (config.IDENTITY). CPU only.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src.ai import identity
from src.ai.report import demo_later_scan
from src.metrics.landmarks import LandmarkDetector
from src.viewer import plotting as P
from src.viewer.runs import load_target


def main():
    ap = argparse.ArgumentParser(description="Draw the identity check figure.")
    ap.add_argument("meshes", nargs="*", help="prepared meshes (default: every data/*_mm.ply)")
    args = ap.parse_args()
    paths = [Path(m) for m in args.meshes] or sorted(config.DATA_DIR.glob("*_mm.ply"))
    if not paths:
        raise SystemExit(f"no prepared meshes in {config.DATA_DIR}")

    detector = LandmarkDetector()
    crops, later_crops, emb, later_emb = [], [], [], []
    try:
        for path in paths:
            ref, _ = load_target(path)
            first, second = detector.detect(ref), detector.detect(demo_later_scan(ref))
            crops.append(identity.crop(first))
            later_crops.append(identity.crop(second))
            emb.append(identity.embedding(first))
            later_emb.append(identity.embedding(second))
    finally:
        detector.close()
    emb, later_emb = np.array(emb), np.array(later_emb)
    matrix = emb @ emb.T                                      # embeddings have length 1: this is the cosine
    same = np.sum(emb * later_emb, axis=1)
    limit = config.IDENTITY["min_similarity"]
    names = [p.stem.removesuffix("_mm") for p in paths]

    n = len(paths)
    fig = plt.figure(figsize=(3.0 * n + 6.5, 7.6))
    grid = fig.add_gridspec(2, n + 2, left=0.02, right=0.97, top=0.8, bottom=0.1, wspace=0.08, hspace=0.25,
                            width_ratios=[1] * n + [0.25, 1.9])
    for i in range(n):
        for row, (img, title) in enumerate(((crops[i], f"{names[i]}\nfirst scan"),
                                            (later_crops[i], f"simulated second scan\nsimilarity {same[i]:.2f}"))):
            ax = fig.add_subplot(grid[row, i])
            ax.imshow(img)
            ax.set_title(title, fontsize=10)
            ax.set_xticks([]), ax.set_yticks([])
    ax = fig.add_subplot(grid[:, n + 1])
    ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=12,
                    color="black" if matrix[i, j] > 0.6 else "white")
    ax.set_xticks(range(n), names, rotation=20, ha="right")
    ax.set_yticks(range(n), names)
    ax.set_title(f"similarity between first scans\n(the report warns below {limit:g})", fontsize=10)
    P.figure_header(fig, "Identity check: what the face recognition model sees",
                    "Untextured renders of the meshes, cropped to ArcFace's template. Same head re-scanned (bottom row) "
                    "against different heads (right).")
    P.figure_footer(fig, "SIMULATED second scans: a real second scan will score lower. Weak evidence, not proof.")
    out = config.RESULTS_DIR / "identity.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)

    different = matrix[~np.eye(n, dtype=bool)]
    print(f"same head, simulated second scan: {same.min():.2f} to {same.max():.2f}")
    if n > 1:
        print(f"different heads (first scans): {different.min():.2f} to {different.max():.2f}")
    print(f"warn limit: {limit:g}")
    print("saved", out)


if __name__ == "__main__":
    main()
