"""Load, clean and describe triangle meshes.

Adapted from the early prepare_mesh.py / check_mesh.py scripts, but with paths and
scale coming from config.py and results returned as data instead of printed, so
tests and later modules (quality checker, report) can reuse them.
All lengths are millimeters.
"""

from pathlib import Path

import numpy as np
import open3d as o3d

import config


class MeshNotFound(FileNotFoundError):
    """The mesh file does not exist. A separate type because the real meshes are private (git
    ignores data/*): the tests turn this into a skip with a reason (tests/conftest.py)."""


def load_mesh(path=None, scale=None):
    """Read a mesh and apply the per-file scale factor from config.MESH_SCALES.

    `scale` multiplies all coordinates; files not listed in config.MESH_SCALES
    (including everything made by prepare_mesh.py) get 1.0. It is the single place
    where unit problems are corrected, so no other module ever rescales a mesh.
    """
    path = config.DEFAULT_MESH if path is None else path
    scale = config.MESH_SCALES.get(Path(path).name, 1.0) if scale is None else scale
    if not Path(path).exists():
        raise MeshNotFound(f"mesh file not found: {path}")
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.vertices) == 0:
        raise ValueError(f"Could not read any vertices from {path}")
    if scale != 1.0:
        mesh.scale(scale, center=(0.0, 0.0, 0.0))
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return mesh


def clean_mesh(mesh):
    """Remove broken geometry (same steps and order as the original script).

    Returns a new mesh; the input is left untouched. Decimation is deliberately not
    done here: head_mm.ply is already decimated and the ICP does its own voxel
    downsampling.
    """
    mesh = o3d.geometry.TriangleMesh(mesh)  # copy
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def mesh_stats(mesh, watertight=False):
    """Basic facts about a mesh as a dict (extent, spacing, topology flags).

    Vertex spacing is estimated as sqrt(surface area / vertex count): on a surface
    sampled roughly uniformly each vertex "owns" about spacing**2 of area.
    watertight is only computed on request (else None): Open3D's check took 68 s on a raw
    400,000-triangle head and nothing in the comparison needs it (found by running the UI on a raw mesh).
    """
    extent = mesh.get_axis_aligned_bounding_box().get_extent()
    n_vertices = len(mesh.vertices)
    return {
        "extent_mm": tuple(float(e) for e in extent),
        "n_vertices": n_vertices,
        "n_triangles": len(mesh.triangles),
        "approx_vertex_spacing_mm": float(np.sqrt(mesh.get_surface_area() / n_vertices)),
        "edge_manifold": mesh.is_edge_manifold(),
        "vertex_manifold": mesh.is_vertex_manifold(),
        "watertight": mesh.is_watertight() if watertight else None,
    }
