import numpy as np
import open3d as o3d

mesh = o3d.io.read_triangle_mesh("data/MaleHead_01.obj")   # the triangulated file from before
mesh.compute_vertex_normals()
mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=100000)

# ---------- 1. UNITS ----------
bbox = mesh.get_axis_aligned_bounding_box()
extent = bbox.get_extent()          # size along X, Y, Z
print("Extent (X, Y, Z):", extent)
print("Largest dimension:", extent.max())
# ---------- 2. ORIENTATION ----------
print("Axis with the largest extent (likely up):", ["X", "Y", "Z"][int(np.argmax(extent))])
print("Center:", mesh.get_center())

axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=extent.max() * 0.6)
o3d.visualization.draw_geometries([mesh, axes], mesh_show_back_face=True)
# ---------- 3. WATERTIGHT ----------
print("Watertight:", mesh.is_watertight())
print("Edge manifold:", mesh.is_edge_manifold())
print("Vertex manifold:", mesh.is_vertex_manifold())
print("Self-intersecting:", mesh.is_self_intersecting())
print("Triangles:", len(mesh.triangles), "| Vertices:", len(mesh.vertices))
if mesh.is_watertight():
    print("Volume:", mesh.get_volume())
edges = mesh.get_non_manifold_edges(allow_boundary_edges=False)
print("Non-manifold edges:", len(edges))