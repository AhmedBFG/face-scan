"""Signed distance between two aligned meshes (the heatmap values).

Convention (kept everywhere, also in the report):
    reference = the earlier / baseline scan (the ICP target)
    compared  = the later scan, already aligned onto the reference
    value > 0 : the compared surface lies OUTWARD of the reference (red: swelling, growth)
    value < 0 : the compared surface lies INWARD  of the reference (blue: shrinkage)
Values are evaluated at every vertex of the compared mesh, so the heatmap lives on
the compared scan.

How: for each compared vertex we find the closest point on the reference surface
(Open3D RaycastingScene, exact point-to-triangle). That gives the unsigned distance.
The sign comes from the reference surface normal at that closest point:
    sign = sign( dot(vertex - closest_point, normal_at_closest_point) )
Why not Open3D's built-in signed distance? It decides inside/outside by ray parity,
which needs a watertight mesh. Scans of a head are open (neck/back), so we use the
normal instead. This needs consistently oriented normals; `_outward_normals` checks
the orientation with the signed volume and flips if needed.

Limits (they go into the report):
 * This is distance to the NEAREST point, not along a fixed direction. On steep
   slopes or for sideways (tangential) shifts it underestimates the real motion.
 * Near sharp edges, folds, or open boundaries the sign can flicker.
 * Vertices with no real counterpart (distance > max_valid_distance_mm) are
   marked invalid instead of reported.
 * A residual alignment error shows up as a smooth low-amplitude pattern in the
   heatmap, indistinguishable from real change of the same size. Milestone 3 measures
   this "noise floor".
"""

from dataclasses import dataclass

import matplotlib
import numpy as np
import open3d as o3d

import config


@dataclass
class DistanceResult:
    signed_mm: np.ndarray       # (n,) signed distance per compared vertex (NaN if invalid)
    valid: np.ndarray           # (n,) bool, False where distance exceeded the validity cap
    closest_points: np.ndarray  # (n, 3) nearest point on the reference surface


def _signed_volume(mesh):
    """Signed volume by the divergence theorem. > 0 means triangles wind outward.

    Exact for closed meshes. For an OPEN mesh (a scan cut at the neck) the sum depends on
    where the mesh sits relative to the origin: moved far enough it changes sign and a
    swelling shows up blue. So the sum is taken around the mesh's own centre, which is
    where the "small opening" approximation holds.
    """
    v = np.asarray(mesh.vertices)
    v = v - v.mean(axis=0)
    t = np.asarray(mesh.triangles)
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _outward_normals(mesh):
    """Vertex normals of `mesh`, flipped if the triangle winding is inward."""
    mesh = o3d.geometry.TriangleMesh(mesh)
    mesh.compute_vertex_normals()
    n = np.asarray(mesh.vertex_normals)
    return n if _signed_volume(mesh) > 0 else -n


def signed_distance(compared_mesh, reference_mesh, max_valid_mm=None):
    """Signed distance of every compared vertex to the reference surface (mm)."""
    cap = config.HEATMAP["max_valid_distance_mm"] if max_valid_mm is None else max_valid_mm

    ref = o3d.t.geometry.TriangleMesh.from_legacy(reference_mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(ref)

    points = np.asarray(compared_mesh.vertices)
    q = scene.compute_closest_points(o3d.core.Tensor(points, dtype=o3d.core.Dtype.Float32))
    closest = q["points"].numpy().astype(float)
    prim = q["primitive_ids"].numpy().astype(int)
    uv = q["primitive_uvs"].numpy().astype(float)

    # Normal at the closest point: barycentric blend of the 3 vertex normals of the
    # hit triangle (smoother than the flat triangle normal, so the sign does not
    # jump from triangle to triangle on a curved surface).
    vn = _outward_normals(reference_mesh)
    tri = np.asarray(reference_mesh.triangles)[prim]
    w1, w2 = uv[:, 0:1], uv[:, 1:2]
    normal = (1 - w1 - w2) * vn[tri[:, 0]] + w1 * vn[tri[:, 1]] + w2 * vn[tri[:, 2]]

    offset = points - closest
    dist = np.linalg.norm(offset, axis=1)
    sign = np.sign(np.einsum("ij,ij->i", offset, normal))
    sign[sign == 0] = 1.0  # exactly on the surface: distance is 0 anyway

    signed = sign * dist
    valid = dist <= cap
    signed = np.where(valid, signed, np.nan)
    return DistanceResult(signed_mm=signed, valid=valid, closest_points=closest)


def distance_colors(signed_mm, saturation_mm=None, colormap=None, invalid_rgb=(0.7, 0.7, 0.7)):
    """Map signed distances to RGB with a diverging colormap, symmetric around 0.

    Distances of +-saturation_mm or more get the full color; 0 maps to the neutral
    middle of the map. A symmetric scale is essential: otherwise the same color
    would mean different things for outward and inward change.
    NaN (invalid) vertices get `invalid_rgb`.
    """
    sat = config.HEATMAP["saturation_mm"] if saturation_mm is None else saturation_mm
    cmap = matplotlib.colormaps[config.HEATMAP["colormap"] if colormap is None else colormap]
    x = np.asarray(signed_mm, dtype=float)
    t = np.clip(x / sat, -1.0, 1.0) * 0.5 + 0.5
    rgb = cmap(np.nan_to_num(t, nan=0.5))[:, :3]
    rgb[np.isnan(x)] = invalid_rgb
    return rgb


def colorize_mesh(compared_mesh, result, saturation_mm=None):
    """Return a copy of the compared mesh with the heatmap as vertex colors."""
    mesh = o3d.geometry.TriangleMesh(compared_mesh)
    mesh.vertex_colors = o3d.utility.Vector3dVector(
        distance_colors(result.signed_mm, saturation_mm))
    return mesh
