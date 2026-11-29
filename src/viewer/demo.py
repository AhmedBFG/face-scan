"""Demo viewer (milestone 6): two scans compared, shown as a heatmap you can turn around.

    face3d\\Scripts\\python.exe -m src.viewer.demo                                  # head_mm.ply, simulated change
    face3d\\Scripts\\python.exe -m src.viewer.demo data\\scan1_mm.ply data\\scan2_mm.ply
    face3d\\Scripts\\python.exe -m src.viewer.demo --screenshot                     # no window, saves a picture

With ONE mesh the second scan is simulated (the same demo change as the PDF report: +3 mm on the
subject's right cheek, -2 mm on the left, noise and head motion), because real repeat scans do not
exist yet. With TWO meshes the second is lined up onto the first and compared.

What you see: the second scan, colored by how far each point moved from the first scan
(red = outward, blue = inward, full color at +-config.HEATMAP["saturation_mm"]).
A yellow ball marks the strongest outward change and a green ball the strongest inward change, but
ONLY when that change is above the noise floor of the first scan: a ball on measurement noise would
look like a finding. The sizes are the same numbers the PDF report prints (report.measure_change).

Keys: 1 heatmap, 2 first scan, 3 second scan (lined up), Q/Esc close.
Mouse: left-drag rotate, wheel zoom, ctrl+left-drag pan.

Limits: the window has no color bar or text (the legend is printed in the console); the simulated
demo shows no real change; not a medical device. Do not run it together with the local LLM or
another GPU job (4 GB of video memory).
"""

import argparse
import json

import open3d as o3d

import config
from src.ai.report import demo_later_scan, measure_change
from src.core.alignment import icp_align
from src.core.distance import colorize_mesh, signed_distance
from src.viewer.runs import load_target, out_dir_for

KEYS = {"1": "heatmap", "2": "first", "3": "second"}


def build_scene(ref, later, noise_floor_mm=None):
    """Everything the window shows, built without opening a window (so it can be tested).

    Returns {"heatmap", "first", "second": meshes, "markers": [balls], "change": as in the report,
    "rmse_mm": alignment residual}. Raises ValueError (from icp_align) when the scans do not line up."""
    align = icp_align(later, ref)
    aligned = o3d.geometry.TriangleMesh(later)
    aligned.transform(align.transform)
    aligned.compute_vertex_normals()
    change, _, _ = measure_change(ref, aligned, noise_floor_mm, None)

    plain = {}
    for name, mesh in (("first", ref), ("second", aligned)):
        plain[name] = o3d.geometry.TriangleMesh(mesh)
        plain[name].compute_vertex_normals()                 # without normals Open3D draws a flat shape
        plain[name].paint_uniform_color(config.VIEWER["plain_rgb"])

    markers = []
    for label, rgb in config.VIEWER["marker_rgb"].items():
        if change[label]["above_floor"]:
            ball = o3d.geometry.TriangleMesh.create_sphere(radius=config.VIEWER["marker_radius_mm"])
            ball.translate(change[label]["point"])
            ball.paint_uniform_color(rgb)
            ball.compute_vertex_normals()
            markers.append(ball)
    return {"heatmap": colorize_mesh(aligned, signed_distance(aligned, ref)), **plain,
            "markers": markers, "change": change, "rmse_mm": align.rmse_mm}


def _window(vis, scene, title, visible=True):
    w, h = config.VIEWER["window_px"]
    vis.create_window(window_name=title, width=w, height=h, visible=visible)
    for g in (scene["heatmap"], *scene["markers"]):
        vis.add_geometry(g)
    vis.get_render_option().mesh_show_back_face = True       # scans are open at the back / under the bust


def show(scene, title="face_scan demo"):
    """The interactive window. Open3D's default camera looks along -Z with Y up, which is the front
    view of a prepared mesh (face along +Z)."""
    vis = o3d.visualization.VisualizerWithKeyCallback()
    _window(vis, scene, title)
    shown = [scene["heatmap"]]

    def switch(name):
        def callback(v):
            # reset_bounding_box=False keeps the camera where the user put it
            v.remove_geometry(shown[0], reset_bounding_box=False)
            shown[0] = scene[name]
            v.add_geometry(shown[0], reset_bounding_box=False)
            return True
        return callback

    for key, name in KEYS.items():
        vis.register_key_callback(ord(key), switch(name))
    vis.run()
    vis.destroy_window()


def screenshot(scene, png):
    """Front view of the heatmap saved as a picture, without showing a window."""
    vis = o3d.visualization.Visualizer()
    _window(vis, scene, "face_scan demo", visible=False)
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(str(png), do_render=True)
    vis.destroy_window()
    return png


def main():
    ap = argparse.ArgumentParser(description="Compare two scans and show the heatmap in a window.")
    ap.add_argument("first", nargs="?", help="first (reference) scan, prepared mesh (default: config.DEFAULT_MESH)")
    ap.add_argument("second", nargs="?", help="second scan; left out = a simulated change of the first scan")
    ap.add_argument("--screenshot", action="store_true",
                    help="save results/<first>/m6_viewer.png instead of opening the window")
    args = ap.parse_args()

    ref, ref_path = load_target(args.first)
    later = load_target(args.second)[0] if args.second else demo_later_scan(ref)
    out = out_dir_for(ref_path)
    summary = out / "summary.json"
    floor = (json.loads(summary.read_text()) if summary.exists() else {}).get("validation", {}).get("noise_floor_mm")
    try:
        scene = build_scene(ref, later, floor)
    except ValueError as e:
        raise SystemExit(f"the two scans could not be lined up, nothing to show: {e}")

    if not args.second:
        print("SIMULATED second scan: +3 mm on the subject's right cheek, -2 mm on the left. No real change.")
    print(f"alignment residual {scene['rmse_mm']:.2f} mm | noise floor "
          + (f"{floor:.2f} mm" if floor is not None else "NOT MEASURED (run src.viewer.validation_figure first)"))
    for label in config.VIEWER["marker_rgb"]:
        c = scene["change"][label]
        print(f"largest {label} change: {c['mm']:.1f} mm {c['where']}"
              + (" (marked)" if c["above_floor"] else " (not marked: not above the noise floor)"))
    print(f"colors: red = outward, blue = inward, full color at +-{config.HEATMAP['saturation_mm']:g} mm; "
          "yellow ball = strongest outward, green ball = strongest inward")
    print("Not a medical device.")
    if args.screenshot:
        print("saved", screenshot(scene, out / "m6_viewer.png"))
    else:
        print("keys: 1 heatmap, 2 first scan, 3 second scan, Q close")
        show(scene)


if __name__ == "__main__":
    main()
