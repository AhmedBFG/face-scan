"""Noise sweep: how small a change can the pipeline find at different noise levels?

    face3d\\Scripts\\python.exe -m src.viewer.noise_sweep data\\head_mm.ply data\\female_head_mm.ply   # ~20 s per head and level
    face3d\\Scripts\\python.exe -m src.viewer.noise_sweep --hutubs-sample 2                           # + 2 HUTUBS heads
    face3d\\Scripts\\python.exe -m src.viewer.noise_sweep --hutubs-sample 55 --workers 10   # every head (58), ~10 min

Every result so far used one simulated noise (0.3 mm per point, independent for every point). The real
scanner is undecided and no real scan exists, so that number is a guess. This script repeats the
validation of the bump harness (src/synthetic/harness.py: bumps of 1, 2, 3 and 5 mm at four sites, the
noise floor from 20 no-change scans) for

    independent noise   every point has its own noise (the old assumption)   0.3 / 0.6 / 1.0 / 1.5 mm
    smooth noise        the same size, but neighbouring points move together  0.3 / 0.6 / 1.0 mm

and reports for each: the noise floor, how many bumps of each height were found, the smallest height
always found, and what the rule-based quality check says about that noise. The result is a RANGE, not a
claim about any scanner: "if your scanner is this noisy, changes smaller than this are not visible".

Why two kinds of noise: the change measurement averages over the 30 nearest points, which removes
independent noise almost completely but cannot remove noise that is the same for all 30. Real noise is
more like the second kind, so it is the harder, more honest case. The quality check's roughness measure
cannot see smooth noise at all (it looks at single points), which the table shows as "pass".

Output: results/noise_sweep/m9_noise_sweep.png, summary.json (per head and pooled) and table.md.
CPU only. All noise is simulated; no real scanner was measured.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

import config
from src.ai.quality import check_scan
from src.synthetic.harness import Harness
from src.synthetic.sites import face_sites_with_notes
from src.viewer import plotting as P
from src.viewer.runs import load_target

KINDS = {"independent": "independent noise", "smooth": "smooth noise (neighbours move together)"}
COLOR = {"independent": P.TEAL, "smooth": P.ORANGE}
VERDICT_ORDER = ("pass", "warn", "fail")


def levels():
    """[(kind, sigma_mm)] in the order of config.NOISE_SWEEP."""
    return [(kind, s) for kind in KINDS for s in config.NOISE_SWEEP[f"{kind}_mm"]]


def measure(mesh, kind, sigma):
    """One head at one noise level: the validation summary plus the quality check's verdict on the noise."""
    cfg = dict(config.SYNTHETIC, sensor_noise_mm=sigma, noise_kind=kind)
    h = Harness(mesh, cfg)
    sites, in_stable, _ = face_sites_with_notes(h.v, config.UP_AXIS)
    s = h.run(sites, in_stable).summary()
    # what the quality check sees in ONE noisy scan of this head (no motion: only the noise matters)
    noisy = o3d.geometry.TriangleMesh(h.ref)
    noisy.vertices = o3d.utility.Vector3dVector(h.v + h.noise(np.random.default_rng(config.SYNTHETIC["random_seed"])))
    noisy.compute_vertex_normals()
    check = next(c for c in check_scan(noisy) if c["name"] == "noise")
    return {"noise_floor_mm": s["noise_floor_mm"],
            "per_height": {k: {"n": v["n"], "found": v["detected"], "read_mm": v["found_mean_mm"]}
                           for k, v in s["per_height"].items()},
            "always_found_mm": s["smallest_height_always_found_mm"],
            "roughness_mm": check["value"], "quality_noise_verdict": check["verdict"]}


def pool(rows):
    """Several heads at one level -> one row: mean and largest noise floor, bumps found summed per
    height, the worst smallest-always-found height (None = not even the biggest was always found), and
    the worst quality verdict."""
    heights = rows[0]["per_height"]
    floors = [r["noise_floor_mm"] for r in rows]
    always = [r["always_found_mm"] for r in rows]
    return {"heads": len(rows), "noise_floor_mean_mm": float(np.mean(floors)), "noise_floor_max_mm": float(max(floors)),
            "found": {h: sum(r["per_height"][h]["found"] for r in rows) for h in heights},
            "n": {h: sum(r["per_height"][h]["n"] for r in rows) for h in heights},
            "always_found_mm": None if None in always else max(always),
            "quality_noise_verdict": max((r["quality_noise_verdict"] for r in rows), key=VERDICT_ORDER.index)}


def markdown_table(pooled):
    """The table for the README: one row per noise level."""
    heights = list(next(iter(pooled.values()))["found"])
    head = ["noise", "level (mm)", "noise floor (mm)", *[f"found at {h} mm" for h in heights],
            "smallest always found", "quality check on this noise"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for key, p in pooled.items():
        kind, sigma = key.split(":")
        always = "none up to " + heights[-1] + " mm" if p["always_found_mm"] is None else f"{p['always_found_mm']:g} mm"
        lines.append("| " + " | ".join([
            KINDS[kind].split(" (")[0], sigma,
            f"{p['noise_floor_mean_mm']:.2f} (max {p['noise_floor_max_mm']:.2f})",
            *[f"{100 * p['found'][h] / p['n'][h]:.0f}%" for h in heights], always,
            p["quality_noise_verdict"].upper()]) + " |")
    return "\n".join(lines)


def draw(pooled, n_heads, png):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.17, wspace=0.28)
    for kind in KINDS:
        keys = [k for k in pooled if k.startswith(kind + ":")]
        x = [float(k.split(":")[1]) for k in keys]
        axes[0].plot(x, [pooled[k]["noise_floor_mean_mm"] for k in keys], "o-", color=COLOR[kind], label=KINDS[kind])
        for h, ax in (("1", axes[1]), ("2", axes[2])):
            ax.plot(x, [100 * pooled[k]["found"][h] / pooled[k]["n"][h] for k in keys], "o-",
                    color=COLOR[kind], label=KINDS[kind])
    axes[0].set_title("noise floor: the largest false change\nwhen nothing changed", fontsize=10)
    axes[0].set_ylabel("mm")
    axes[1].set_title("1 mm bumps found", fontsize=10)
    axes[2].set_title("2 mm bumps found", fontsize=10)
    for ax in axes[1:]:
        ax.set_ylabel("% of bumps found")
        ax.set_ylim(-3, 105)
    for ax in axes:
        ax.set_xlabel("noise of the simulated scan (mm per point)")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="upper left")
    P.figure_header(fig, "Noise sweep: what the pipeline can see at different noise levels",
                    f"{n_heads} heads, bumps of 1-5 mm at four sites, noise floor from 20 no-change scans per level.")
    P.figure_footer(fig, "SIMULATED noise: no real scanner was measured. A range to read, not a claim about any scanner.")
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=130)
    plt.close(fig)
    return png


def sweep_head(path):
    """Every noise level on one head: {level key: measure(...)}. A top-level function so worker processes can run it."""
    mesh = load_target(path)[0]
    return {f"{kind}:{sigma:g}": measure(mesh, kind, sigma) for kind, sigma in levels()}


def main():
    ap = argparse.ArgumentParser(description="Repeat the bump validation at several noise levels.")
    ap.add_argument("meshes", nargs="*", help="prepared meshes (default: every data/*_mm.ply)")
    ap.add_argument("--hutubs-sample", type=int, default=0, metavar="N",
                    help="also use N prepared HUTUBS heads (spread evenly over the list; the number there = all)")
    ap.add_argument("--workers", type=int, default=1,
                    help="heads measured at the same time, each in its own process (CPU only; same results)")
    ap.add_argument("--out-dir", default=str(config.RESULTS_DIR / "noise_sweep"))
    args = ap.parse_args()
    paths = [Path(m) for m in args.meshes] or sorted(config.DATA_DIR.glob("*_mm.ply"))
    if args.hutubs_sample:
        every = sorted(config.HUTUBS_DIR.glob("*_mm.ply"))
        picks = np.linspace(0, len(every) - 1, min(args.hutubs_sample, len(every))) if every else []
        paths += [every[int(round(i))] for i in picks]
    if not paths:
        raise SystemExit("no prepared meshes (see the README)")

    # every scan of a head draws its noise from config's fixed seeds, so the order or the process does not matter
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as pool_:
            results = {}
            for path, res in zip(paths, pool_.map(sweep_head, paths)):
                results[path.stem] = res
                print(f"{len(results)}/{len(paths)} {path.name} done", flush=True)
    else:
        results = {}
        for path in paths:
            print(f"{path.name} ...", flush=True)
            results[path.stem] = sweep_head(path)
    per_head = {}
    for stem, res in results.items():
        for key, row in res.items():
            per_head.setdefault(key, {})[stem] = row
    pooled = {key: pool(list(rows.values())) for key, rows in per_head.items()}

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = markdown_table(pooled)
    (out / "table.md").write_text(table + "\n")
    (out / "summary.json").write_text(json.dumps({"settings": config.SYNTHETIC, "sweep": config.NOISE_SWEEP,
                                                  "heads": [p.stem for p in paths], "pooled": pooled,
                                                  "per_head": per_head}, indent=2))
    print(table)
    print("saved", draw(pooled, len(paths), out / "m9_noise_sweep.png"))


if __name__ == "__main__":
    main()
