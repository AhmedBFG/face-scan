import trimesh,open3d as o3d
tm = trimesh.load("data/MaleHead_01.obj", force="mesh")   # splits polygons into triangles and merges parts
mesh = o3d.geometry.TriangleMesh(
    o3d.utility.Vector3dVector(tm.vertices),
    o3d.utility.Vector3iVector(tm.faces))
mesh.compute_vertex_normals()
o3d.io.write_triangle_mesh("data/MaleHead_01_tri.ply", mesh)   # save it once, then load this one from now on
print(mesh)
o3d.visualization.draw_geometries([mesh])