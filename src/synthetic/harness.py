"""Validation harness: how small a change can the pipeline find, and how well?

For one reference mesh it builds simulated "later scans" with known bumps, runs the real
pipeline (random rigid motion + sensor noise -> stable-region alignment -> signed
distance) and compares the result with the truth. It reports

  size error     how much of the added height the program finds (matched estimate, below)
  location error how far the strongest measured change is from the true bump centre
  noise floor    what the pipeline reports when NOTHING changed (the no-change case):
                 the biggest false change anywhere on the head, over several repeats.
                 Changes below it must not be reported as real.
  detection      a bump counts as found if its smoothed peak exceeds the noise floor, has
                 the right sign, and sits within one bump radius of the truth.

How a bump is measured (no truth used except for scoring):
 1. Average the signed-distance field over the `smoothing_neighbours` nearest vertices. This
    kills single-vertex noise but is much smaller than a bump, so the peak barely shrinks.
    (Over the k nearest vertices, not a fixed radius: a radius is nearly empty where a
    mesh is sparse, which let single noisy vertices pose as 1 mm "changes".)
 2. The strongest |smoothed value| on the head is the FOUND location and its value is
    the found peak (what a person reading the heatmap would see).
 3. Found height: least-squares fit of the known bump shape centred on the found location,
        a = sum(s_i * d_i) / sum(s_i^2),   s_i = bump_shape(|v_i - found centre|)
    It uses all vertices under the bump, so it is far less noisy than a single reading.
Only the head is evaluated (above the neck); the shoulders carry the lever-arm alignment
error and are not part of a face study.

Limits (they go into the report): noise is independent Gaussian per vertex and the motion
is rigid, which is kinder than a real scanner (correlated noise, expression changes,
hair, holes); bumps are smooth cosine shapes; the same mesh is both reference and base
of the later scan, so there is no re-sampling difference between the scans; all numbers
depend on the mesh scale in config.MESH_SCALES. This validates the pipeline's geometry,
not clinical accuracy.
"""

from dataclasses import asdict, dataclass

import numpy as np
import open3d as o3d
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import config
from src.core.alignment import icp_align
from src.core.distance import signed_distance
from src.core.orientation import find_neck_height
from src.synthetic.bumps import apply_changes, bump_shape


def random_motion(rng, cfg):
    """4x4 random rigid motion: a turn of up to cfg max_rotation_deg about a random axis and a shift of
    up to cfg max_shift_mm in a random direction, each drawn between motion_min_fraction x the maximum
    and the maximum. Shared by the bump harness and the landmark harness."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    lo = cfg["motion_min_fraction"]
    angle = np.radians(rng.uniform(lo, 1.0) * cfg["max_rotation_deg"])
    shift_dir = rng.normal(size=3)
    shift_dir /= np.linalg.norm(shift_dir)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
    T[:3, 3] = shift_dir * rng.uniform(lo, 1.0) * cfg["max_shift_mm"]
    return T


@dataclass
class Trial:
    site: str
    height_mm: float               # what was added (truth)
    repeat: int
    in_stable: bool                # bump sits on an area used for alignment
    found_height_mm: float         # matched estimate at the found location
    found_peak_mm: float           # smoothed value at the strongest point
    location_error_mm: float
    alignment_rmse_mm: float
    detected: bool = False         # filled in once the noise floor is known


@dataclass
class ValidationResult:
    trials: list
    noise_floor_mm: float          # largest false change seen in any no-change repeat
    noise_floor_mean_mm: float     # mean over repeats of that largest false change
    noise_vertex_p95_mm: float     # mean over repeats of the 95th percentile of |d| (unsmoothed)
    noise_repeats: int
    settings: dict

    def summary(self):
        """Aggregate numbers (plain dict, JSON-friendly)."""
        def agg(rows):
            if not rows:
                return None
            found = np.array([t.found_height_mm for t in rows])
            truth = np.array([t.height_mm for t in rows])
            loc = np.array([t.location_error_mm for t in rows])
            det = sum(t.detected for t in rows)
            return {
                "n": len(rows),
                "found_mean_mm": round(float(found.mean()), 3),
                "found_std_mm": round(float(found.std()), 3),
                "size_error_mean_mm": round(float((found - truth).mean()), 3),
                "size_error_abs_mean_mm": round(float(np.abs(found - truth).mean()), 3),
                "location_error_mean_mm": round(float(loc.mean()), 2),
                "location_error_max_mm": round(float(loc.max()), 2),
                "detected": det,
                "detection_rate": round(det / len(rows), 3),
            }

        heights = sorted({t.height_mm for t in self.trials})
        sites = sorted({t.site for t in self.trials})
        detected_all = [h for h in heights if all(t.detected for t in self.trials if t.height_mm == h)]
        return {
            "noise_floor_mm": round(self.noise_floor_mm, 3),
            "noise_floor_mean_mm": round(self.noise_floor_mean_mm, 3),
            "noise_vertex_p95_mm": round(self.noise_vertex_p95_mm, 3),
            "noise_repeats": self.noise_repeats,
            "per_height": {f"{h:g}": agg([t for t in self.trials if t.height_mm == h]) for h in heights},
            "per_site": {s: agg([t for t in self.trials if t.site == s]) for s in sites},
            "overall": agg(self.trials),
            "smallest_height_always_found_mm": min([abs(h) for h in detected_all]) if detected_all else None,
            "settings": self.settings,
        }


class Harness:
    """Holds one reference mesh and everything that can be precomputed for it."""

    def __init__(self, ref_mesh, cfg=None):
        self.cfg = dict(config.SYNTHETIC if cfg is None else cfg)
        self.ref = o3d.geometry.TriangleMesh(ref_mesh)
        self.ref.compute_vertex_normals()
        self.v = np.asarray(self.ref.vertices)
        up = "xyz".index(config.UP_AXIS)
        neck = find_neck_height(self.v, config.UP_AXIS, search=config.PREPARE["neck_search_fraction"])
        head_height = self.v[:, up].max() - neck
        # evaluated area: head + a strip below the neck line (keeps the chin in, shoulders out)
        self.head = self.v[:, up] >= neck - self.cfg["eval_below_neck_fraction"] * head_height
        self._build_smoother(self.cfg["smoothing_neighbours"])

    # --- smoothing ---------------------------------------------------------
    def _build_smoother(self, k):
        """Sparse averaging operator: each vertex becomes the mean of its k nearest
        vertices (itself included). Built once per mesh; applying it is one mat-vec."""
        n = len(self.v)
        k = min(int(k), n)
        _, idx = cKDTree(self.v).query(self.v, k=k)
        rows = np.repeat(np.arange(n), k)
        self._W = csr_matrix((np.full(n * k, 1.0 / k), (rows, idx.ravel())), shape=(n, n))

    def smooth(self, d):
        """Neighbourhood mean of a per-vertex field; NaN (invalid) vertices are skipped."""
        ok = ~np.isnan(d)
        num = self._W @ np.where(ok, d, 0.0)
        den = self._W @ ok.astype(float)       # weight of the valid vertices in each patch
        return np.where(den > 0, num / np.maximum(den, 1e-9), 0.0)

    # --- one simulated scan ------------------------------------------------
    def noise(self, rng):
        """Position noise (n_vertices x 3, mm) of one simulated scan, standard deviation sensor_noise_mm.

        'independent': each vertex and axis has its own Gaussian value. 'smooth': that noise averaged over
        each vertex's smoothing_neighbours nearest vertices (the same operator the change measurement
        uses) and scaled back to the same standard deviation. It then varies slowly over the surface, so
        averaging 30 neighbours, which removes independent noise, removes almost none of it: it is the
        harder case, and what real noise looks like more than independent noise does.
        shortcut: one correlation length (the smoothing patch, ~6 mm); upgrade when a real scan's noise
        has been measured."""
        sigma = self.cfg["sensor_noise_mm"]
        if self.cfg.get("noise_kind", "independent") != "smooth":
            return rng.normal(0.0, sigma, self.v.shape)
        wave = self._W @ rng.normal(0.0, 1.0, self.v.shape)
        return wave * (sigma / wave.std())

    def scan(self, changes, rng, after=None):
        """Simulated later scan -> (signed distance per vertex after alignment, alignment rmse).
        `after`: optional 4x4 motion applied AFTER the alignment, i.e. a deliberate leftover
        misalignment (used by src/ai/change_type.py); the rmse returned is from before it."""
        later = apply_changes(self.ref, changes) if changes else o3d.geometry.TriangleMesh(self.ref)
        noise = self.noise(rng)
        later.vertices = o3d.utility.Vector3dVector(np.asarray(later.vertices) + noise)

        later.transform(random_motion(rng, self.cfg))

        align = icp_align(later, self.ref)
        later.transform(align.transform)
        if after is not None:
            later.transform(after)
        return signed_distance(later, self.ref).signed_mm, align.rmse_mm

    # --- measuring ---------------------------------------------------------
    def strongest(self, d):
        """(index, smoothed value) of the strongest change on the head."""
        s = self.smooth(d)
        i = int(np.argmax(np.where(self.head, np.abs(s), -1.0)))
        return i, float(s[i])

    def _fit_height(self, d, centre, radius_mm):
        """Least-squares height of the known bump shape centred at `centre` (head only)."""
        shape = bump_shape(np.linalg.norm(self.v - centre, axis=1), radius_mm) * self.head
        denom = float(shape @ shape)
        return float(shape @ np.nan_to_num(d) / denom) if denom > 0 else 0.0

    # --- the experiment ----------------------------------------------------
    def run(self, sites, in_stable=None, heights=None, trials=None, noise_repeats=None,
            seed=None, progress=None):
        """Run the no-change repeats, then every (site, height, repeat) trial.

        sites: {name: surface point}; in_stable: {name: bool} (only used for reporting).
        progress: optional callable(done, total, label) for long runs.
        """
        c = self.cfg
        heights = list(c["bump_heights_mm"] if heights is None else heights)
        trials = c["trials_per_cell"] if trials is None else trials
        noise_repeats = c["noise_repeats"] if noise_repeats is None else noise_repeats
        radius = c["bump_radius_mm"]
        in_stable = in_stable or {}

        total = noise_repeats + len(sites) * len(heights) * trials
        seeds = iter(np.random.SeedSequence(c["random_seed"] if seed is None else seed).spawn(total))
        done = 0

        # 1. no-change case: what does the pipeline report when nothing changed?
        peaks, p95s = [], []
        for k in range(noise_repeats):
            d, _ = self.scan([], np.random.default_rng(next(seeds)))
            _, peak = self.strongest(d)
            peaks.append(abs(peak))
            p95s.append(float(np.nanpercentile(np.abs(d[self.head]), 95)))
            done += 1
            if progress:
                progress(done, total, "no-change repeat")
        floor = float(max(peaks)) if peaks else 0.0

        # 2. bumps of known size at known places
        results = []
        for name, centre in sites.items():
            for h in heights:
                for r in range(trials):
                    d, rmse = self.scan([(centre, radius, h)], np.random.default_rng(next(seeds)))
                    i, peak = self.strongest(d)
                    found_centre = self.v[i]
                    loc = float(np.linalg.norm(found_centre - centre))
                    t = Trial(site=name, height_mm=float(h), repeat=r, in_stable=bool(in_stable.get(name, False)),
                              found_height_mm=self._fit_height(d, found_centre, radius),
                              found_peak_mm=peak, location_error_mm=loc, alignment_rmse_mm=float(rmse))
                    t.detected = bool(abs(peak) > floor and np.sign(peak) == np.sign(h) and loc < radius)
                    results.append(t)
                    done += 1
                    if progress:
                        progress(done, total, f"{name}, {h:+g} mm")

        return ValidationResult(
            trials=results, noise_floor_mm=floor,
            noise_floor_mean_mm=float(np.mean(peaks)) if peaks else 0.0,
            noise_vertex_p95_mm=float(np.mean(p95s)) if p95s else 0.0,
            noise_repeats=noise_repeats,
            settings={"sensor_noise_mm": c["sensor_noise_mm"], "noise_kind": c.get("noise_kind", "independent"),
                      "bump_radius_mm": radius,
                      "heights_mm": heights, "trials_per_cell": trials,
                      "smoothing_neighbours": c["smoothing_neighbours"],
                      "max_rotation_deg": c["max_rotation_deg"], "max_shift_mm": c["max_shift_mm"],
                      "random_seed": c["random_seed"] if seed is None else seed})


def trials_as_rows(result):
    """List of plain dicts, one per trial (for CSV)."""
    return [asdict(t) for t in result.trials]
