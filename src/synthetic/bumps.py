"""Known, smooth bumps used to test the pipeline with a ground truth.

A bump is a cosine-shaped displacement of the surface along its own normals:
    height(r) = h * 0.5 * (1 + cos(pi * r / R))   for r < R, else 0
It has full height h at the centre, falls smoothly to 0 at radius R and has no
edges, so it looks like a swelling (h > 0) or a dent (h < 0), not like a step.
This module knows nothing about faces; where to put bumps on a face is in sites.py.
"""

import numpy as np
import open3d as o3d


def bump_shape(r, radius_mm):
    """Unit-height bump profile: 1 at r = 0, 0 at r >= radius_mm (array in, array out)."""
    r = np.asarray(r, dtype=float)
    return np.where(r < radius_mm, 0.5 * (1.0 + np.cos(np.pi * np.minimum(r, radius_mm) / radius_mm)), 0.0)


def smooth_bump(vertices, centre, radius_mm, height_mm):
    """Per-vertex displacement (mm) of one bump centred at `centre` (straight-line distance)."""
    d = np.linalg.norm(np.asarray(vertices) - np.asarray(centre), axis=1)
    return height_mm * bump_shape(d, radius_mm)


def apply_changes(mesh, changes):
    """Copy of `mesh` with bumps added along the vertex normals.

    changes: list of (centre_xyz, radius_mm, height_mm). Heights add up where bumps
    overlap. Returns a new mesh; the input is not modified.
    """
    v = np.asarray(mesh.vertices)
    amounts = np.zeros(len(v))
    for centre, radius, height in changes:
        amounts += smooth_bump(v, centre, radius, height)
    out = o3d.geometry.TriangleMesh(mesh)
    out.vertices = o3d.utility.Vector3dVector(v + np.asarray(mesh.vertex_normals) * amounts[:, None])
    out.compute_vertex_normals()
    return out
