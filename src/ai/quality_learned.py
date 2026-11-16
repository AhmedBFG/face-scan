"""Learned scan quality checker, compared honestly with the rules of src/ai/quality.py.

Question: can a small network, shown simulated good and bad scans, judge "usable / not usable"
better than the two hand-set rules (holes, noise)?

    scans     copies of a head with random noise and, in half of them, one round hole (degrade)
    truth     usable = noise and hole below the limits in config.QUALITY_LEARNED
    features  what the network sees: hole share, size of the largest hole, surface roughness
    rules     "usable" when the holes AND the noise check of quality.check_scan both pass

Tested by leaving one head out: the network never saw the head it is judged on.

Only holes and noise are simulated, so only those two rules are compared; the point-density rule
is left out (it would call every scan of the coarse Ten24 head a warning, whatever was simulated).

Result on the three heads (60 scans each): rules 174 of 180 correct, network 168. The rules are
as good or better on every head and explain themselves, so they stay.

Limits: the truth is defined by the same reasoning the rules' limits came from, so the rules are
partly marking their own homework. The defects are simulated (independent noise, one round hole);
a real scanner fails in other ways. A hole that happens to touch the open edge of the scan merges
with it and is seen by neither method. The network gives no reason; the rules do. The network is
NOT used in the report: the rule-based check stays the one that runs.
"""

import numpy as np
import open3d as o3d

import config
from src.ai.classifier import SmallClassifier
from src.ai.quality import check_scan, hole_report, roughness_mm

CLASSES = ("usable", "not usable")


def features(mesh):
    """[log10 of the hole share, diameter of the largest hole (mm), roughness (mm)]. The log because
    hole shares span 0.0001 to 0.05: without it the small ones all look like zero."""
    h = hole_report(mesh)
    return [float(np.log10(h["hole_fraction"] + 1e-5)), h["largest_hole_mm"], roughness_mm(mesh)]


def rule_label(mesh):
    """What the rule-based check says, on the two defects simulated here."""
    verdicts = [c["verdict"] for c in check_scan(mesh) if c["name"] in ("holes", "noise")]
    return "usable" if all(v == "pass" for v in verdicts) else "not usable"


def degrade(mesh, rng):
    """(a simulated scan of `mesh` with random noise and maybe a hole, its true label)."""
    cfg = config.QUALITY_LEARNED
    v, t = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    noise = rng.uniform(*cfg["noise_mm"])
    hole = rng.uniform(*cfg["hole_mm"]) if rng.random() < cfg["hole_share"] else 0.0
    out = o3d.geometry.TriangleMesh(mesh)
    if hole:
        centre = v[rng.integers(len(v))]
        keep = np.linalg.norm(v[t].mean(axis=1) - centre, axis=1) > hole / 2.0
        out.triangles = o3d.utility.Vector3iVector(t[keep])
        out.remove_unreferenced_vertices()
    p = np.asarray(out.vertices)
    out.vertices = o3d.utility.Vector3dVector(p + rng.normal(0.0, noise, p.shape))
    out.compute_vertex_normals()
    usable = noise <= cfg["usable_noise_mm"] and hole <= cfg["usable_hole_mm"]
    return out, CLASSES[0] if usable else CLASSES[1]


def simulate(mesh, n=None, seed=None):
    """n simulated scans of one head -> {"x": features, "truth": labels, "rules": the rules' labels}."""
    cfg = config.QUALITY_LEARNED
    rng = np.random.default_rng(cfg["random_seed"] if seed is None else seed)
    x, truth, rules = [], [], []
    for _ in range(cfg["scans_per_head"] if n is None else n):
        scan, label = degrade(mesh, rng)
        x.append(features(scan))
        truth.append(label)
        rules.append(rule_label(scan))
    return {"x": np.array(x), "truth": truth, "rules": rules}


def leave_one_out(heads):
    """heads: {name: simulate(...)}, at least two. For every head: train on the others, judge on this
    one, and count for both methods how many scans got the true label. `missed` = a scan that is not
    usable but was called usable (the dangerous mistake)."""
    if len(heads) < 2:
        raise ValueError("leave-one-out needs at least two heads")
    results = {}
    for name, test in heads.items():
        others = [h for n, h in heads.items() if n != name]
        model = SmallClassifier(CLASSES).fit(np.concatenate([h["x"] for h in others]),
                                             [label for h in others for label in h["truth"]])
        row = {"n": len(test["truth"]), "not_usable": test["truth"].count(CLASSES[1])}
        for method, said in (("rules", test["rules"]), ("learned", model.predict(test["x"]))):
            row[method] = {"correct": sum(s == t for s, t in zip(said, test["truth"])),
                           "missed": sum(s == CLASSES[0] and t == CLASSES[1] for s, t in zip(said, test["truth"]))}
        results[name] = row
    return results
