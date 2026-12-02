"""Rule-based scan quality check (milestone 5, tier 1): is a scan good enough to be compared?

Four simple rules, each giving pass / warn / fail WITH a reason in plain words. No learning is involved:
every rule is a measured number against a limit from config.QUALITY, so a verdict can always be explained.

  holes          area missing inside the surface, as a share of the surface
  noise          how rough the surface is at the scale of single vertices
  point density  how far apart the vertices are
  alignment      how well the two scans line up on the stable regions (the residual)

The first three are per scan (check_scan), the last one is for the pair (check_alignment). The overall
verdict is the worst single one (overall_verdict): one failed rule is enough to distrust a comparison.

Limits (for the report): the thresholds are starting values tuned on two computer models with simulated
noise, not on real scans. Roughness cannot see noise that a scanner app has already smoothed away, and it
reads real fine detail (hair, beard) as noise. Nothing here knows about faces.
"""

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import config
from src.core.mesh_io import mesh_stats

ORDER = ("pass", "warn", "fail")


def _check(scan, name, verdict, value, unit, reason):
    return {"scan": scan, "name": name, "verdict": verdict, "value": value, "unit": unit, "reason": reason}


def _grade(value, warn, fail):
    """pass up to `warn`, warn up to `fail`, fail above."""
    return "fail" if value > fail else "warn" if value > warn else "pass"


# ----------------------------------------------------------------------------
# Holes
# ----------------------------------------------------------------------------
def _open_loops(mesh):
    """Every closed chain of open edges as (area_mm2, perimeter_mm), biggest first.

    An edge that belongs to only ONE triangle lies on the border of the surface. Connected border edges
    form a loop: either a hole or the place where the scan ends. The area of a loop is that of a fan of
    triangles from the loop's centre to each of its edges; unlike perimeter^2 / 4 pi it does not grow
    when the border is jagged (which it always is after decimation).
    """
    v, t = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    edges = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    unique, count = np.unique(edges, axis=0, return_counts=True)
    border = unique[count == 1]
    if len(border) == 0:
        return []
    graph = coo_matrix((np.ones(len(border)), (border[:, 0], border[:, 1])), shape=(len(v), len(v)))
    _, label = connected_components(graph, directed=False)
    loops = []
    for lab in np.unique(label[border[:, 0]]):
        a, b = v[border[label[border[:, 0]] == lab]].transpose(1, 0, 2)      # the two ends of each edge
        centre = np.vstack([a, b]).mean(axis=0)
        perimeter = float(np.linalg.norm(a - b, axis=1).sum())
        area = float(0.5 * np.linalg.norm(np.cross(a - centre, b - centre), axis=1).sum())
        loops.append((area, perimeter))
    return sorted(loops, reverse=True)


def _diameter(area_mm2):
    """Diameter of the circle with this area."""
    return float(2.0 * np.sqrt(area_mm2 / np.pi))


def hole_report(mesh):
    """{hole_fraction, hole_area_mm2, n_holes, largest_hole_mm, scan_edge_mm}.

    The biggest opening counts as the edge of the scan, not as a hole, when it is at least
    config scan_edge_min_diameter_mm wide (scan_edge_mm = the length of that edge, else 0).
    largest_hole_mm is the diameter of a circle with the area of the biggest hole.
    hole_fraction = hole area / (mesh area + hole area)."""
    loops = _open_loops(mesh)
    edge = 0.0
    if loops and _diameter(loops[0][0]) >= config.QUALITY["scan_edge_min_diameter_mm"]:
        edge = loops.pop(0)[1]
    areas = [a for a, _ in loops]
    hole_area = float(sum(areas))
    return {
        "hole_fraction": hole_area / (mesh.get_surface_area() + hole_area),
        "hole_area_mm2": hole_area,
        "n_holes": len(areas),
        "largest_hole_mm": _diameter(max(areas)) if areas else 0.0,
        "scan_edge_mm": edge,
    }


# ----------------------------------------------------------------------------
# Noise
# ----------------------------------------------------------------------------
def roughness_mm(mesh):
    """Median distance of a vertex from the average of its edge neighbours, measured along the normal.

    On a smooth surface a vertex lies almost exactly between its neighbours (what is left is curvature:
    spacing^2 / 4 x radius, ~0.02 mm on a head). Per-vertex noise pushes every vertex off that average
    independently, so the value grows in proportion to the noise (factor config roughness_per_noise_mm).
    The median, not the mean: real sharp features (ears, nostrils, eyelids) are few and must not count.
    """
    if not mesh.has_vertex_normals():
        mesh = o3d.geometry.TriangleMesh(mesh)
        mesh.compute_vertex_normals()
    v, t, normals = np.asarray(mesh.vertices), np.asarray(mesh.triangles), np.asarray(mesh.vertex_normals)
    i = np.concatenate([t[:, 0], t[:, 1], t[:, 2], t[:, 1], t[:, 2], t[:, 0]])
    j = np.concatenate([t[:, 1], t[:, 2], t[:, 0], t[:, 0], t[:, 1], t[:, 2]])
    adjacency = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v), len(v))).tocsr()
    adjacency.data[:] = 1.0                                   # an edge shared by two triangles counts once
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    used = degree > 0
    mean = (adjacency @ v)[used] / degree[used, None]
    return float(np.median(np.abs(np.einsum("ij,ij->i", v[used] - mean, normals[used]))))


# ----------------------------------------------------------------------------
# The checks
# ----------------------------------------------------------------------------
def check_scan(mesh, scan="scan"):
    """Holes, noise and point density of ONE scan: a list of three checks, each a dict
    {scan, name, verdict, value, unit, reason}."""
    q = config.QUALITY
    checks = []

    h = hole_report(mesh)
    verdict = _grade(h["hole_fraction"], q["max_hole_fraction_warn"], q["max_hole_fraction_fail"])
    if h["n_holes"]:
        reason = (f"{h['n_holes']} hole(s) covering {h['hole_fraction'] * 100:.2f}% of the surface, the largest "
                  f"about {h['largest_hole_mm']:.0f} mm across (warn above {q['max_hole_fraction_warn'] * 100:g}%, "
                  f"fail above {q['max_hole_fraction_fail'] * 100:g}%)")
    else:
        reason = "no holes in the surface"
    if h["scan_edge_mm"]:
        reason += f"; the {h['scan_edge_mm']:.0f} mm open edge where the scan ends is not counted"
    checks.append(_check(scan, "holes", verdict, round(h["hole_fraction"] * 100, 3), "%", reason))

    rough = roughness_mm(mesh)
    noise = rough / q["roughness_per_noise_mm"]
    verdict = _grade(rough, q["max_roughness_mm_warn"], q["max_roughness_mm_fail"])
    reason = (f"surface roughness {rough:.2f} mm, which corresponds to about {noise:.1f} mm of noise per point "
              f"(warn above {q['max_roughness_mm_warn']:g} mm, fail above {q['max_roughness_mm_fail']:g} mm)")
    if verdict == "warn":
        reason += "; noisier than the validation assumed, so its noise floor is too optimistic for this scan"
    elif verdict == "fail":
        reason += "; small changes drown in this much noise"
    checks.append(_check(scan, "noise", verdict, round(rough, 3), "mm", reason))

    spacing = mesh_stats(mesh)["approx_vertex_spacing_mm"]
    verdict = _grade(spacing, q["max_vertex_spacing_mm_warn"], q["max_vertex_spacing_mm_fail"])
    reason = (f"points are about {spacing:.1f} mm apart (warn above {q['max_vertex_spacing_mm_warn']:g} mm, "
              f"fail above {q['max_vertex_spacing_mm_fail']:g} mm)")
    if verdict != "pass":
        reason += "; too coarse to show small changes"
    elif spacing < q["min_vertex_spacing_mm"]:
        verdict = "warn"
        reason = (f"points are only {spacing:.2f} mm apart (below {q['min_vertex_spacing_mm']:g} mm): the scan "
                  "is not decimated or not in millimetres; prepare it with src.core.prepare_mesh")
    checks.append(_check(scan, "point density", verdict, round(spacing, 3), "mm", reason))
    return checks


def check_alignment(rmse_mm=None, error=None, scan="both scans"):
    """The alignment residual of a pair of scans as a check.

    Pass `rmse_mm` (AlignmentResult.rmse_mm) after a successful icp_align, or `error` = the ValueError
    icp_align raised. icp_align refuses to return an alignment above the fail limit, so in practice a
    fail always arrives as that exception and its message becomes the reason."""
    q = config.QUALITY
    if error is not None:
        return _check(scan, "alignment", "fail", None, "mm", str(error))
    verdict = _grade(rmse_mm, q["max_alignment_rmse_mm_warn"], q["max_alignment_rmse_mm_fail"])
    reason = (f"the stable regions (forehead, ear level) line up to {rmse_mm:.2f} mm "
              f"(warn above {q['max_alignment_rmse_mm_warn']:g} mm, fail above {q['max_alignment_rmse_mm_fail']:g} mm)")
    if verdict != "pass":
        reason += "; leftover misalignment shows up as fake change in the heatmap"
    return _check(scan, "alignment", verdict, round(rmse_mm, 3), "mm", reason)


def check_identity(similarity, scan="both scans"):
    """The face recognition similarity of the two scans (src/ai/identity.py) as a check. It can only
    warn, never fail: on untextured renders it is weak evidence, and a comparison of the right person
    must not be thrown away because of it."""
    limit = config.IDENTITY["min_similarity"]
    if similarity >= limit:
        return _check(scan, "identity", "pass", round(similarity, 3), "",
                      f"the two faces look like the same person to the face recognition model "
                      f"(similarity {similarity:.2f}, warn below {limit:g}); weak evidence, not proof")
    return _check(scan, "identity", "warn", round(similarity, 3), "",
                  f"the two faces do NOT look like the same person to the face recognition model "
                  f"(similarity {similarity:.2f}, warn below {limit:g}); check that both scans are of one person")


def check_noise_kind(noise, floor_kind, scan="both scans"):
    """Does the noise of this comparison match the noise the noise floor was measured with?

    `noise` is report.measure_change's {"kind", "smoothness", "by"} (src/ai/noise_kind.py); `floor_kind` the kind
    the floor was simulated with ('independent' / 'smooth'), None when there is no floor. Only one mismatch
    matters: smooth noise against a floor measured with independent noise. Smooth noise survives the averaging,
    so its false changes are two to three times larger (noise sweep, 58 heads) and changes near that floor may be noise.
    The other way round the floor is higher than needed: on the safe side. It can only warn."""
    seen = (f"the change map's noise looks {noise['kind'].upper()} (smoothness {noise['smoothness']:.2f}: about 0.3 "
            f"for independent noise, 0.7 for smooth; decided by the {noise['by']})")
    if noise["kind"] == "smooth" and floor_kind == "independent":
        return _check(scan, "noise kind", "warn", noise["smoothness"], "",
                      seen + ", but the noise floor was measured with independent noise. Smooth noise gives about "
                      "two to three times larger false changes, so a change near the floor may be noise: measure the floor "
                      "again with smooth noise (validation_figure --noise-kind smooth)")
    fits = ("" if floor_kind is None else
            "; the noise floor was measured with the same kind" if floor_kind == noise["kind"] else
            "; the noise floor was measured with smooth noise, which is on the safe side")
    return _check(scan, "noise kind", "pass", noise["smoothness"], "", seen + fits)


def overall_verdict(checks):
    """The worst verdict among the checks."""
    return max((c["verdict"] for c in checks), key=ORDER.index)
