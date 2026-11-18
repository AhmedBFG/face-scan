"""Anomaly detector (milestone 7b, stretch): a small autoencoder that learns what "nothing changed"
looks like, compared honestly with the simple baseline.

The idea. Compare two scans of a face where nothing changed and the signed-distance map is not zero:
it shows sensor noise and a smooth leftover of the alignment. An autoencoder is a network that must
squeeze its input through a narrow middle and rebuild it. Trained ONLY on small patches of such
no-change maps, it learns to rebuild their few typical patterns. A patch with a real change is
something it never saw: it comes back wrong, and the size of that error is the anomaly score.

    patch       5x5 "picture" of the distance map around one point, laid on the surface (PatchGrid)
    score       root-mean-square difference between a patch and its rebuilt version
    alarm limit the largest score seen in no-change scans of the same head

The baseline it must beat is what the rest of the project already does: the strongest change of
the smoothed distance map, against the noise floor (Harness.strongest). Both get their limit by the
SAME rule (largest value over the same no-change scans of that head) and are judged on the SAME
simulated scans, so the comparison is like for like. One difference stays: the baseline also has to
get the direction (outward/inward) right, the autoencoder gives no direction at all.

Why patches of the CHANGE map and not of the face shape: there are three heads. An autoencoder of
face shape would need thousands of faces, and a smooth swelling is itself a normal-looking piece of
skin. What "no change" looks like can be simulated in any amount.

Training is tested fairly by leaving one head out: the network never sees the head it is judged on.

Second experiment (smoothed()): the same network on the SMOOTHED map, to test the guess that the first
one lost because its score was mostly single-vertex noise. Result on the three heads: 1 mm bumps found
6 of 36 (raw map 1, baseline 31), but it then MISSED 9 of the 108 larger bumps that the raw-map network
found all of. On 55 more heads (HUTUBS) smoothing lifted 1 mm detection from 5% to 67% (baseline 94%),
so the noise guess was largely right, and the baseline stays the better method. Why the smoothed network
misses some large bumps was not investigated.

Limits: every scan is simulated (independent noise per vertex, rigid motion, smooth round bumps);
three heads; a real scanner's noise has patterns this network was never shown and would flag. Runs
on the CPU (PyTorch, CPU build): the network has about 1000 weights. Not a medical device.
"""

from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

import config
from src.synthetic.harness import Harness
from src.synthetic.sites import face_sites_with_notes


class PatchGrid:
    """Turns a per-vertex field of one mesh into square patches around chosen vertices.

    Each patch lies in the tangent plane of its centre (the plane touching the surface there): one
    axis points "up the face", the other sideways, so the same pixel means the same direction in
    every patch. A pixel is the mean of the field over the vertices that fall into it. Working in
    millimeters (not in "the k nearest vertices") is what lets one network serve meshes of different
    density. Everything is precomputed into one sparse matrix; making patches is one multiplication."""

    def __init__(self, vertices, normals, centres, radius_mm=None, cells=None):
        cfg = config.ANOMALY
        radius = cfg["patch_radius_mm"] if radius_mm is None else radius_mm
        self.cells = cfg["cells"] if cells is None else cells
        self.centres = vertices[centres]
        n = normals[centres]
        up = np.eye(3)["xyz".index(config.UP_AXIS)]
        t1 = up - (n @ up)[:, None] * n                      # "up", flattened into the tangent plane
        # where the surface faces straight up (top of the head) "up" has no direction in the plane:
        # use the x axis there
        x_axis = np.array([1.0, 0.0, 0.0])
        t1 = np.where((np.linalg.norm(t1, axis=1) < 0.2)[:, None], x_axis - n[:, :1] * n, t1)
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(n, t1)

        # a square of half-width `radius` reaches radius * sqrt(2) at its corners
        k = min(len(vertices), cfg["max_neighbours"])
        dist, idx = cKDTree(vertices).query(self.centres, k=k, distance_upper_bound=radius * np.sqrt(2.0))
        ok = np.isfinite(dist)                               # missing neighbours come back as inf
        offset = vertices[np.where(ok, idx, 0)] - self.centres[:, None, :]
        size = 2.0 * radius / self.cells
        iu = np.floor((np.einsum("nkc,nc->nk", offset, t1) + radius) / size).astype(int)
        iv = np.floor((np.einsum("nkc,nc->nk", offset, t2) + radius) / size).astype(int)
        ok &= (iu >= 0) & (iu < self.cells) & (iv >= 0) & (iv < self.cells)
        rows = (np.arange(len(self.centres))[:, None] * self.cells ** 2 + iv * self.cells + iu)[ok]
        W = csr_matrix((np.ones(len(rows)), (rows, idx[ok])), shape=(len(self.centres) * self.cells ** 2, len(vertices)))
        counts = np.asarray(W.sum(axis=1)).ravel()
        self._W = diags(1.0 / np.maximum(counts, 1.0)) @ W   # sum -> mean; an empty pixel stays 0 (= no change)

    def patches(self, field):
        """(number of centres, cells*cells): row = one patch, pixel order row by row."""
        return (self._W @ np.nan_to_num(field)).reshape(len(self.centres), -1)


class AutoEncoder(torch.nn.Module):
    """inputs -> hidden -> bottleneck -> hidden -> inputs. tanh squashes every layer into -1..1, so
    the middle cannot pass on values far outside what it saw in training: a patch much stronger
    than noise cannot be rebuilt, which is exactly what should raise the score."""

    def __init__(self, inputs, hidden=None, bottleneck=None):
        super().__init__()
        cfg = config.ANOMALY
        hidden = cfg["hidden"] if hidden is None else hidden
        bottleneck = cfg["bottleneck"] if bottleneck is None else bottleneck
        T, L = torch.nn.Tanh, torch.nn.Linear
        self.net = torch.nn.Sequential(L(inputs, hidden), T(), L(hidden, bottleneck), T(),
                                       L(bottleneck, hidden), T(), L(hidden, inputs))

    def forward(self, x):
        return self.net(x)


def train(patches, epochs=None, seed=None):
    """Fit an autoencoder to no-change patches (rows; already divided by the head's noise scale)."""
    cfg = config.ANOMALY
    torch.manual_seed(cfg["random_seed"] if seed is None else seed)
    x = torch.as_tensor(np.asarray(patches), dtype=torch.float32)
    model = AutoEncoder(x.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    for _ in range(cfg["epochs"] if epochs is None else epochs):
        for batch in torch.randperm(len(x)).split(cfg["batch_size"]):
            optimiser.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x[batch]), x[batch])
            loss.backward()
            optimiser.step()
    return model.eval()


def scores(model, patches):
    """Anomaly score of every patch: RMS difference between the patch and what the network rebuilt."""
    x = torch.as_tensor(np.asarray(patches), dtype=torch.float32)
    with torch.no_grad():
        return torch.sqrt(torch.mean((model(x) - x) ** 2, dim=1)).numpy()


# ----------------------------------------------------------------------------
# The comparison with the baseline
# ----------------------------------------------------------------------------
@dataclass
class Head:
    name: str
    harness: Harness
    grid: PatchGrid
    scale: float           # std of this head's no-change patches: patches are divided by it, so the
                           # network sees "times the noise" whatever the mesh density
    calibration: list      # distance maps of no-change scans (training data + alarm limits)
    fresh: list            # more no-change scans, used only to count false alarms
    bumps: list            # (site, height_mm, centre, distance map)
    smoothed: bool = False  # second experiment: the network gets the map averaged like the baseline's

    def patches(self, d):
        """The patches of one distance map as the network gets them (in units of this head's noise)."""
        return self.grid.patches(self.harness.smooth(d) if self.smoothed else d) / self.scale


def _set_scale(head):
    head.scale = 1.0
    head.scale = float(np.std(np.concatenate([head.patches(d) for d in head.calibration])))
    return head


def smoothed(head):
    """The same simulated scans of `head`, for the second experiment: the network is trained and
    judged on the SMOOTHED distance map (mean over the 30 nearest vertices, exactly what the baseline
    looks at) instead of the raw one. It tests the guess that the first network lost because its score
    was mostly single-vertex noise, which no network can rebuild."""
    return _set_scale(replace(head, smoothed=True))


def simulate(name, mesh, seed=None):
    """All simulated scans of one head: no-change scans and bumps of every test height at the four
    face sites, with the harness' own noise and motion (config.SYNTHETIC)."""
    cfg, syn = config.ANOMALY, config.SYNTHETIC
    h = Harness(mesh)
    seed = cfg["random_seed"] if seed is None else seed
    rng = np.random.default_rng(seed)
    on_head = np.flatnonzero(h.head)
    centres = rng.choice(on_head, size=min(cfg["centres_per_head"], len(on_head)), replace=False)
    grid = PatchGrid(h.v, np.asarray(h.ref.vertex_normals), centres)
    sites, _, _ = face_sites_with_notes(h.v, config.UP_AXIS)
    seeds = iter(np.random.SeedSequence(seed).spawn(10000))
    # float32: 88 maps per head; with 58 heads float64 would need about 4.6 GB in all
    scan = lambda changes: h.scan(changes, np.random.default_rng(next(seeds)))[0].astype(np.float32)
    calibration = [scan([]) for _ in range(cfg["calibration_scans"])]
    fresh = [scan([]) for _ in range(cfg["false_alarm_scans"])]
    bumps = [(site, float(height), centre, scan([(centre, syn["bump_radius_mm"], height)]))
             for site, centre in sites.items() for height in syn["bump_heights_mm"]
             for _ in range(syn["trials_per_cell"])]
    return _set_scale(Head(name, h, grid, 1.0, calibration, fresh, bumps))


def training_patches(head):
    return np.concatenate([head.patches(d) for d in head.calibration])


def evaluate(model, head):
    """Both methods on the scans of one head. Returns a plain dict (JSON-friendly)."""
    radius = config.SYNTHETIC["bump_radius_mm"]
    h = head.harness

    def baseline(d):                                         # (strength, signed value, place)
        i, peak = h.strongest(d)
        return abs(peak), peak, h.v[i]

    def autoencoder(d):                                      # (score, place)
        s = scores(model, head.patches(d))
        j = int(np.argmax(s))
        return float(s[j]), head.grid.centres[j]

    limit_b = max(baseline(d)[0] for d in head.calibration)
    limit_a = max(autoencoder(d)[0] for d in head.calibration)
    out = {"baseline_limit_mm": round(limit_b, 3), "autoencoder_limit": round(limit_a, 3),
           "false_alarm_scans": len(head.fresh),
           "false_alarms": {"baseline": sum(baseline(d)[0] > limit_b for d in head.fresh),
                            "autoencoder": sum(autoencoder(d)[0] > limit_a for d in head.fresh)},
           "per_height": {}}
    for height in sorted({b[1] for b in head.bumps}):
        found_b = found_a = n = 0
        for _, hgt, centre, d in head.bumps:
            if hgt != height:
                continue
            n += 1
            strength, peak, place = baseline(d)
            found_b += bool(strength > limit_b and np.sign(peak) == np.sign(height)
                            and np.linalg.norm(place - centre) < radius)
            score, place = autoencoder(d)
            found_a += bool(score > limit_a and np.linalg.norm(place - centre) < radius)
        out["per_height"][f"{height:g}"] = {"n": n, "baseline": found_b, "autoencoder": found_a}
    return out


def fold_split(n, folds):
    """Indices of n heads in min(n, folds) groups, round robin: with the paths sorted by name,
    every group gets heads from every source. With n <= folds every head is its own group."""
    k = min(n, folds)
    return [list(range(i, n, k)) for i in range(k)]


def training_set(heads, max_patches, rng):
    """The training patches of `heads`, at most max_patches in all, the same number from each head
    (a head with fewer gives all it has). Nothing is dropped while the total fits."""
    per = max_patches // len(heads)
    parts = [training_patches(h) for h in heads]
    return np.concatenate([p if len(p) <= per else p[rng.choice(len(p), per, replace=False)] for p in parts])


def leave_one_out(heads, folds=None, max_patches=None):
    """Judge every head with a network trained only on OTHER heads.

    The heads are split into config.ANOMALY folds; for each group one network is trained on the
    no-change scans of all the heads outside it (at most max_training_patches) and judges the heads
    inside it. With no more heads than folds this is plain leave-one-out.
    heads: list of Head (at least two). Returns {head name: evaluate(...)}, in the order of `heads`."""
    if len(heads) < 2:
        raise ValueError("leave-one-out needs at least two heads")
    cfg = config.ANOMALY
    rng = np.random.default_rng(cfg["random_seed"])
    cap = cfg["max_training_patches"] if max_patches is None else max_patches
    results = {h.name: None for h in heads}
    for fold in fold_split(len(heads), cfg["folds"] if folds is None else folds):
        model = train(training_set([h for i, h in enumerate(heads) if i not in fold], cap, rng))
        for i in fold:
            results[heads[i].name] = evaluate(model, heads[i])
    return results
