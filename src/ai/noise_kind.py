"""Noise-kind detector: is the noise in a comparison SMOOTH or INDEPENDENT? Compared with a hand rule.

Why it matters: the noise floor is measured with simulated noise of one kind. Smooth noise (neighbouring
points move together, what real scanners and their smoothing filters tend to give) survives the averaging
that removes independent noise, so it gives two to three times larger false changes (noise sweep in the
README). A floor measured with independent noise is then too low, and noise is reported as change: that is
the false alarm of folder mode's February scan. The quality check's roughness rule cannot see smooth noise
(it measures how far a point sits from its neighbours, and with smooth noise they moved together).

What is measured, on the change map of ONE comparison (signed distance per point, head only):
  smoothness    spread of the map averaged over each point's 30 nearest points / spread of the raw map
                (independent noise: about 1/sqrt(30) = 0.18; smooth noise: close to 1)
  smoothness2   the same after averaging twice (a patch about twice as wide)
  log_spread    log10 of the raw spread in mm
Spreads are robust (1.4826 x median absolute deviation), so a real local change, a few percent of the head,
barely moves them. A small network (src/ai/classifier.py) learns the two classes from simulated scans and is
tested by leaving one head out; the hand rule is one line: smooth when smoothness > config.NOISE_KIND
rule_smoothness, a limit set from geometry before any result was seen.

Limits: both noise kinds are simulated models (smooth = independent noise averaged over the 30-point patch);
a real scanner's noise may be smooth over a different distance. The map holds the noise of BOTH scans and any
leftover misalignment (which is smooth too). It names the kind of noise, not its cause.
"""

import numpy as np

import config
from src.ai.classifier import SmallClassifier
from src.synthetic.harness import Harness

CLASSES = ("independent", "smooth")


def _spread(x):
    return 1.4826 * float(np.median(np.abs(x - np.median(x))))


def features(harness, d):
    """[smoothness, smoothness2, log_spread] of the change map `d` on harness's mesh (see the module text)."""
    ok = harness.head & ~np.isnan(d)
    once = harness.smooth(d)
    twice = harness.smooth(np.where(harness.head, once, np.nan))
    raw = max(_spread(d[ok]), 1e-9)
    return [_spread(once[ok]) / raw, _spread(twice[ok]) / raw, float(np.log10(raw))]


def rule_label(f):
    return CLASSES[1] if f[0] > config.NOISE_KIND["rule_smoothness"] else CLASSES[0]


def detect(harness, d):
    """{"kind", "smoothness", "by"} for the change map `d`: the saved network's answer when
    config.NOISE_KIND model exists (it was better in both tests, README), else the hand rule's."""
    f = features(harness, d)
    path = config.NOISE_KIND["model"]
    kind, by = rule_label(f), "hand rule (no trained network in models/)"
    if path.exists():
        try:
            kind, by = SmallClassifier.load(path).predict([f])[0], "small network"
        except Exception as e:      # an old or broken file must not stop the whole comparison: the rule decides
            by = f"hand rule (the saved network could not be used: {type(e).__name__}; run src.viewer.noise_kind_figure)"
    return {"kind": kind, "smoothness": round(f[0], 3), "by": by}


def simulate(mesh, seed=None):
    """Simulated scans of one head, half of each noise kind -> {"x": features, "truth": kinds, "noise_mm"}."""
    cfg = config.NOISE_KIND
    h = Harness(mesh)
    rng = np.random.default_rng(cfg["random_seed"] if seed is None else seed)
    on_head = np.flatnonzero(h.head)
    x, truth, sizes = [], [], []
    for i in range(cfg["scans_per_head"]):
        kind = CLASSES[i % 2]
        h.cfg["noise_kind"], h.cfg["sensor_noise_mm"] = kind, float(rng.uniform(*cfg["noise_mm"]))
        bump = []
        if rng.random() < cfg["bump_share"]:
            bump = [(h.v[rng.choice(on_head)], config.SYNTHETIC["bump_radius_mm"],
                     rng.uniform(*cfg["height_mm"]) * rng.choice([-1.0, 1.0]))]
        x.append(features(h, h.scan(bump, rng)[0]))
        truth.append(kind)
        sizes.append(round(h.cfg["sensor_noise_mm"], 3))
    return {"x": np.array(x), "truth": truth, "noise_mm": sizes}


def leave_one_out(heads):
    """heads: {name: simulate(...)}, at least two. For every head: train on the others, label this one with
    the network and with the rule. Returns per head {n, rule, learned (correct counts), wrong: {method:
    [noise mm of every scan it got wrong]}}."""
    if len(heads) < 2:
        raise ValueError("leave-one-out needs at least two heads")
    results = {}
    for name, test in heads.items():
        others = [h for n, h in heads.items() if n != name]
        model = SmallClassifier(CLASSES).fit(np.concatenate([h["x"] for h in others]),
                                             [label for h in others for label in h["truth"]])
        row = {"n": len(test["truth"]), "wrong": {}}
        for method, said in (("rule", [rule_label(f) for f in test["x"]]), ("learned", model.predict(test["x"]))):
            wrong = [(t, mm) for s, t, mm in zip(said, test["truth"], test["noise_mm"]) if s != t]
            row[method] = row["n"] - len(wrong)
            row["wrong"][method] = wrong
        results[name] = row
    return results
