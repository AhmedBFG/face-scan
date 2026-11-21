"""Quick interactive look at a mesh (Open3D window).

    face3d\\Scripts\\python.exe -m src.viewer.view_mesh                 # head_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.view_mesh --regions --nose
    face3d\\Scripts\\python.exe -m src.viewer.view_mesh path\\to\\other.ply

Mouse: left-drag rotate, wheel zoom, ctrl+left-drag (or middle) pan.
Keys: Q/Esc close, L toggle lighting, B toggle back-face display.

Overlays (all optional):
  axes     always shown: X red, Y green, Z blue, length 60 mm at the origin.
  --regions   colors the stable regions used by the alignment (red = forehead box,
              green/blue = ear-level side boxes) so you can check them by eye.
  --nose      gold sphere at the detected nose tip (face-direction check).
Scale and paths come from config.py (the per-file scale in MESH_SCALES is applied on load).
Do not run this at the same time as a GPU-heavy job such as the local LLM.
"""

import argparse

import numpy as np
import open3d as o3d

import config
from src.core.alignment import region_boxes, points_in_boxes
from src.core.mesh_io import clean_mesh, load_mesh, mesh_stats
from src.core.orientation import find_nose_tip
from src.viewer.runs import scale_of

REGION_COLORS = {
    "forehead": (0.85, 0.15, 0.15),
    "right_ear_area": (0.15, 0.65, 0.15),
    "left_ear_area": (0.15, 0.35, 0.85),
}


def main():
    ap = argparse.ArgumentParser(description="View a mesh in an Open3D window.")
    ap.add_argument("path", nargs="?", default=None, help="mesh file (default: config.DEFAULT_MESH)")
    ap.add_argument("--regions", action="store_true", help="color the stable regions")
    ap.add_argument("--nose", action="store_true", help="mark the detected nose tip")
    args = ap.parse_args()

    mesh = clean_mesh(load_mesh(args.path))
    stats = mesh_stats(mesh, watertight=True)
    print("extent X,Y,Z (mm): %.1f, %.1f, %.1f | vertices %d | triangles %d"
          % (*stats["extent_mm"], stats["n_vertices"], stats["n_triangles"]))
    scale = scale_of(args.path or config.DEFAULT_MESH)
    print(f"mesh scale applied: {scale:g}" + (" (an ESTIMATE, see config.py)" if scale != 1.0 else "")
          + f"; watertight: {stats['watertight']}")

    geoms = []
    v = np.asarray(mesh.vertices)
    mesh.paint_uniform_color((0.78, 0.78, 0.78))

    if args.regions:
        colors = np.tile((0.78, 0.78, 0.78), (len(v), 1))
        boxes = region_boxes(v, config.PROFILES[config.ACTIVE_PROFILE])
        for name, box in boxes.items():
            colors[points_in_boxes(v, {name: box})] = REGION_COLORS.get(name, (0.9, 0.6, 0.1))
        mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

    geoms.append(mesh)
    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=60.0))

    if args.nose:
        direction, nose, scores = find_nose_tip(v, config.UP_AXIS)
        print(f"face direction: {direction} (config says {config.FACE_AXIS}); nose tip {nose.round(1)}")
        ball = o3d.geometry.TriangleMesh.create_sphere(radius=3.0)
        ball.translate(nose)
        ball.paint_uniform_color((1.0, 0.8, 0.0))
        geoms.append(ball)

    o3d.visualization.draw_geometries(
        geoms, window_name="face_scan mesh viewer", mesh_show_back_face=True)


if __name__ == "__main__":
    main()
