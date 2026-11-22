"""Makes the moving pictures of the presentation into presentation/assets/ (git-ignored), as looping GIFs.

    PYTHONPATH=. face3d\\Scripts\\python.exe presentation\\make_motion.py

  spin_points / spin_wire / spin_shaded .gif   the HUTUBS head swaying left and right (slide 1 and 2)
  align_move .gif                              the second scan sliding and turning onto the first (slide 5)

Why GIF: PowerPoint plays an animated GIF by itself in slide-show mode, loops it, and it needs no extra codec or package
(an mp4 needs H.264 and a cover image). The head sways about +-35 degrees instead of turning all the way round because
the back of the working mesh is open and would look broken. Each GIF uses one shared 128-colour palette: a palette per
frame would flicker. Frames are rendered offscreen with Open3D, same as make_assets.py.
"""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).parent))
from make_assets import A, CARD, LAV, PINK, ROOT, SKY, VIOLET, colored_cloud, config, icp_align, load_target, ramp   # noqa: E402

SWAY_DEG, CENTRE_DEG, ELEVATION = 35.0, 29.0, 0.12        # the still pictures look from 29 degrees to the side, a little from above


def sway_fronts(n):
    """Camera directions for one smooth left-right cycle: starts and ends at the same view, so the GIF loops without a jump."""
    yaw = np.deg2rad(CENTRE_DEG + SWAY_DEG * np.sin(2 * np.pi * np.arange(n) / n))
    return [(np.sin(a), ELEVATION, np.cos(a)) for a in yaw]


def capture(geoms, fronts, size, point_size, zoom, lookat, per_frame=None):
    """Render one frame per entry of fronts; per_frame(i) may change the geometry first (it returns the geometry to update)."""
    vis = o3d.visualization.Visualizer()
    vis.create_window(width=size, height=size, visible=False)
    for g in geoms:
        vis.add_geometry(g)
    opt = vis.get_render_option()
    opt.background_color = np.array(CARD) / 255.0
    opt.point_size = point_size
    opt.mesh_show_back_face = True
    opt.line_width = 1.0
    ctr = vis.get_view_control()
    frames = []
    for i, front in enumerate(fronts):
        if per_frame is not None:
            for g in per_frame(i):
                vis.update_geometry(g)
        ctr.set_front(list(np.array(front) / np.linalg.norm(front)))
        ctr.set_up([0, 1, 0])
        ctr.set_lookat(list(lookat))
        ctr.set_zoom(zoom)
        vis.poll_events()
        vis.update_renderer()
        img = np.asarray(vis.capture_screen_float_buffer(do_render=True))
        frames.append(Image.fromarray((img * 255).astype(np.uint8)))
    vis.destroy_window()
    return frames


def save_gif(frames, name, ms):
    palette = Image.new("RGB", (frames[0].width * 4, frames[0].height))
    for k in range(4):                                       # one palette that fits four frames spread over the cycle
        palette.paste(frames[k * len(frames) // 4], (k * frames[0].width, 0))
    pal = palette.quantize(colors=128, dither=Image.Dither.NONE)
    out = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    out[0].save(A / name, save_all=True, append_images=out[1:], duration=ms, loop=0, disposal=1)
    print(f"{name}: {len(frames)} frames, {(A / name).stat().st_size / 1e6:.1f} MB")


def spin_heads(n=48, size=560):
    head, _ = load_target(config.HUTUBS_DIR / "hutubs_pp10_mm.ply")
    v = np.asarray(head.vertices)
    h = (v[:, 1] - v[:, 1].min()) / np.ptp(v[:, 1])
    points = colored_cloud(v, [np.array(ramp(1 - x, (PINK, VIOLET, SKY))) / 255 for x in h])
    coarse = head.simplify_quadric_decimation(target_number_of_triangles=5000)
    wire = o3d.geometry.LineSet.create_from_triangle_mesh(coarse)
    wire.paint_uniform_color(np.array(SKY) / 255)
    shaded = o3d.geometry.TriangleMesh(head)
    shaded.compute_vertex_normals()
    shaded.paint_uniform_color(np.array(LAV) / 255 * 0.92)
    for name, g, ps, centre in (("spin_points.gif", points, 2.0, points.get_center()), ("spin_wire.gif", wire, 1.0, coarse.get_center()),
                                ("spin_shaded.gif", shaded, 1.0, shaded.get_center())):
        save_gif(capture([g], sway_fronts(n), size, ps, 0.62, centre), name, 70)


def align_move(size=540):
    """The second scan starts where the scanner left it and slides onto the first: the ICP result, shown in steps."""
    pairs = sorted((ROOT / "data" / "sim_scans").glob("sim_hutubs_pp10_good_*_A.ply"), key=lambda p: p.stat().st_mtime)
    if not pairs:
        print("no HUTUBS good-scanner session in data/sim_scans: align_move.gif skipped")
        return
    a, _ = load_target(pairs[-1])
    b, _ = load_target(str(pairs[-1]).replace("_A.ply", "_B.ply"))
    T = icp_align(b, a).transform
    rot, shift = Rotation.from_matrix(T[:3, :3]), T[:3, 3]
    pa, pb = np.asarray(a.vertices)[::3], np.asarray(b.vertices)[::3]
    cloud_a = colored_cloud(pa, np.tile(np.array(SKY) / 255, (len(pa), 1)))
    cloud_b = colored_cloud(pb, np.tile(np.array(PINK) / 255, (len(pb), 1)))
    slerp = Slerp([0, 1], Rotation.concatenate([Rotation.identity(), rot]))
    ease = lambda t: t * t * (3 - 2 * t)                                  # slow start and end, like a hand settling
    path = [0.0] * 8 + [ease(t) for t in np.linspace(0, 1, 26)] + [1.0] * 10
    path = path + path[::-1]                                              # slide in, hold, slide back, hold: loops without a jump

    def step(i):
        t = path[i]
        cloud_b.points = o3d.utility.Vector3dVector(slerp([t]).apply(pb) + t * shift)
        return [cloud_b]

    save_gif(capture([cloud_a, cloud_b], [(0.95, 0.12, 0.3)] * len(path), size, 3.4, 0.5, a.get_center(), per_frame=step), "align_move.gif", 50)


if __name__ == "__main__":
    spin_heads()
    align_move()
