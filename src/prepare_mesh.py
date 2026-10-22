import numpy as np
import open3d as o3d

mesh = o3d.io.read_triangle_mesh("data/MaleHead_01.obj")

# clean up broken geometry
mesh.remove_duplicated_vertices()
mesh.remove_duplicated_triangles()
mesh.remove_degenerate_triangles()
mesh.remove_non_manifold_edges()
mesh.remove_unreferenced_vertices()
mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=100000)
# center at origin
mesh.translate(-mesh.get_center())
mesh.compute_vertex_normals()

# report
extent = mesh.get_axis_aligned_bounding_box().get_extent()
print("Extent (mm):", extent)
print("Vertices:", len(mesh.vertices), "| Triangles:", len(mesh.triangles))
print("Edge manifold:", mesh.is_edge_manifold())
print("Vertex manifold:", mesh.is_vertex_manifold())
print("Watertight:", mesh.is_watertight())

# approximate vertex spacing = sqrt(surface area / vertices)
spacing = np.sqrt(mesh.get_surface_area() / len(mesh.vertices))
print(f"Approx. vertex spacing: {spacing:.2f} mm")

axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=100)
o3d.visualization.draw_geometries([mesh, axes], mesh_show_back_face=True)

o3d.io.write_triangle_mesh("data/head_mm.ply", mesh)