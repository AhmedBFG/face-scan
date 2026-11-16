"""Change-type classifier: what SHAPE does a measured change have? Compared with a hand rule.

The heatmap says where the surface moved and how far. This module tries to add one descriptive
word about the pattern:

    no change               nothing above the noise floor
    local change            a bump or dent about 40 mm across
    broad change            the same, about 100 mm across
    leftover misalignment   the two scans are slightly tilted against each other, so one side reads
                            outward and the other inward although nothing changed

It describes a shape and NEVER a cause: "broad change" is not "swelling", and nothing here can tell
a real change from a different expression, hair or pose. Not a medical device.

Five numbers describe a change map (features); a small network (src/ai/classifier.py) learns the
four classes from simulated scans and is tested by leaving one head out. It is compared with a
four-line hand rule whose two limits were set from geometry before any result was seen
(config.CHANGE_TYPE), because a learned method must show it beats the simple one.

Result on the three heads (80 scans each): hand rule 208 of 240 correct, network 196. The rule
called 13 no-change scans "misalignment" (its noise floor comes from only 10 scans); the network
called 22 broad changes "local".

Limits: every scan is simulated; the classes are exactly the four things that were simulated, so a
real change that is none of them (two changes at once, an expression) still gets one of the four
labels. Changes start at 2 mm; smaller ones are at the noise floor. Three heads. The label is NOT
used in the report.
"""

import numpy as np
from scipy.spatial.transform import Rotation

import config
from src.ai.classifier import SmallClassifier
from src.synthetic.harness import Harness

CLASSES = ("no change", "local change", "broad change", "leftover misalignment")


def features(harness, d, floor):
    """Five numbers describing the change map `d` (signed distance per vertex) of one scan:
      strength   the strongest smoothed change, in units of the noise floor
      opposite   the strongest change in the OTHER direction, as a share of the strongest (0..1+)
      area       log10 of the share of the head that changed more than half as much as the peak
      spread_mm  how far that area lies from the peak (root mean square distance)
      level      the mean |change| over the head, in units of the noise floor
    The first and last are divided by the floor so that heads with different noise can share one
    network; spread is in mm, so it does not depend on the mesh density."""
    s = np.where(harness.head, harness.smooth(d), 0.0)
    i = int(np.argmax(np.abs(s)))
    peak = max(abs(float(s[i])), 1e-9)
    same = np.sign(s[i]) * s                                  # positive where the surface moved the peak's way
    core = same >= 0.5 * abs(s[i])                            # never empty: the peak itself is in it
    spread = float(np.sqrt(np.mean(np.sum((harness.v[core] - harness.v[i]) ** 2, axis=1))))
    return [peak / floor, float(max(-same.min(), 0.0)) / peak, float(np.log10(core.sum() / harness.head.sum())),
            spread, float(np.abs(s[harness.head]).mean()) / floor]


def rule_label(f):
    """The hand rule the network is compared with (limits and reasons in config.CHANGE_TYPE)."""
    cfg = config.CHANGE_TYPE
    strength, opposite, _, spread, _ = f
    if strength <= 1.0:
        return CLASSES[0]
    if opposite >= cfg["rule_opposite"]:
        return CLASSES[3]
    return CLASSES[2] if spread > cfg["rule_spread_mm"] else CLASSES[1]


def _tilt(rng, centre, degrees):
    """4x4 rotation by `degrees` about a random axis through `centre`."""
    axis = rng.normal(size=3)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.radians(degrees)).as_matrix()
    T[:3, 3] = centre - T[:3, :3] @ centre
    return T


def simulate(mesh, seed=None):
    """Simulated scans of every class on one head -> {"x": features, "truth": class names}."""
    cfg = config.CHANGE_TYPE
    h = Harness(mesh)
    rng = np.random.default_rng(cfg["random_seed"] if seed is None else seed)
    on_head = np.flatnonzero(h.head)
    centre = h.v[on_head].mean(axis=0)
    floor = max(abs(h.strongest(h.scan([], rng)[0])[1]) for _ in range(cfg["calibration_scans"]))

    def bump(radius):
        height = rng.uniform(*cfg["height_mm"]) * rng.choice([-1.0, 1.0])
        return [(h.v[rng.choice(on_head)], radius, height)]

    makers = {
        CLASSES[0]: lambda: h.scan([], rng),
        CLASSES[1]: lambda: h.scan(bump(config.SYNTHETIC["bump_radius_mm"]), rng),
        CLASSES[2]: lambda: h.scan(bump(cfg["broad_radius_mm"]), rng),
        CLASSES[3]: lambda: h.scan([], rng, after=_tilt(rng, centre, rng.uniform(*cfg["tilt_deg"]))),
    }
    x, truth = [], []
    for label, make in makers.items():
        for _ in range(cfg["scans_per_class"]):
            x.append(features(h, make()[0], floor))
            truth.append(label)
    return {"x": np.array(x), "truth": truth, "noise_floor_mm": round(floor, 3)}


def leave_one_out(heads):
    """heads: {name: simulate(...)}, at least two. For every head: train on the others, label this
    one with the network and with the hand rule. Returns per head {n, rule, learned (correct counts),
    confusion: {method: rows = true class, columns = given class, in CLASSES order}}."""
    if len(heads) < 2:
        raise ValueError("leave-one-out needs at least two heads")
    results = {}
    for name, test in heads.items():
        others = [h for n, h in heads.items() if n != name]
        model = SmallClassifier(CLASSES).fit(np.concatenate([h["x"] for h in others]),
                                             [label for h in others for label in h["truth"]])
        row = {"n": len(test["truth"]), "noise_floor_mm": test["noise_floor_mm"], "confusion": {}}
        for method, said in (("rule", [rule_label(f) for f in test["x"]]), ("learned", model.predict(test["x"]))):
            table = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
            for s, t in zip(said, test["truth"]):
                table[CLASSES.index(t), CLASSES.index(s)] += 1
            row[method] = int(np.trace(table))
            row["confusion"][method] = table.tolist()
        results[name] = row
    return results
