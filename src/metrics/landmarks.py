"""Face landmark distances on a mesh (milestone 4).

MediaPipe finds landmarks in 2D PHOTOS, our scans are 3D meshes. The bridge is a virtual camera:

  1. render_front: look at the mesh from the front with a pinhole camera and shade it like a
     photo (Open3D ray casting on the CPU, no GPU). Besides the picture we keep, for every
     pixel, the exact 3D point the ray hit.
  2. LandmarkDetector.detect: run MediaPipe's Face Landmarker on that picture (locally; nothing is
     uploaded) to get 478 landmarks in pixel coordinates.
  3. sample_points: turn each landmark pixel into a 3D point on the mesh by looking up (and bilinearly
     interpolating) the stored ray hits. The depth is therefore the real depth of the scan in mm;
     MediaPipe's own z is never used (it is not metric).
  4. landmark_metrics: distances between those 3D points, in mm.

Conventions: meshes come from prepare_mesh (millimeters, Y up, the face looks along +Z). In the
picture, as in a normal photo, +X (the subject's LEFT) is on the image RIGHT. Open3D's own pixel grid
runs the other way (columns toward -X, rows bottom-up), which mirrored a first prototype: render_front
flips both axes, and a test guards it, because left/right matter in the report.

Limits (they go into the report): the detector was trained on photos and these are shaded gray-skin
renders with closed eyes: it works on the two test heads but nothing guarantees every mesh; landmark
positions are the detector's best guess of anatomical points (a statistical prior), so they jitter by
a mm or more between scans of the same face: measure that jitter (src/synthetic/landmark_harness.py)
before treating any difference as real; a face turned far from frontal is not handled.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d

import config
from src.core.alignment import head_box


class LandmarkError(RuntimeError):
    """A landmark could not be found or placed on the mesh."""


@dataclass
class FrontView:
    image: np.ndarray      # (H, W, 3) float in [0, 1]: upright and NOT mirrored (image right = +X)
    points: np.ndarray     # (H, W, 3) 3D point under each pixel (mm), NaN where the ray misses the mesh
    hit: np.ndarray        # (H, W) bool: the ray hit the mesh


@dataclass
class Landmarks:
    points: dict           # name -> (3,) 3D point on the mesh (mm), names as in config indices
    pixels: np.ndarray     # (478, 2) all detected landmarks in pixel coordinates
    view: FrontView


def render_front(mesh, centre=None, half_extent=None, size=None, distance_mm=None, light=None):
    """Photo-like front view of `mesh` plus the 3D point under every pixel.

    By default the camera is framed on the head (head_box): the picture shows +-half_extent mm around
    `centre` at the camera's focus distance. For meshes that are not heads pass both explicitly.
    `light`: direction towards the light (default: the first of config render lights).
    """
    cfg = config.LANDMARKS["render"]
    size = cfg["size_px"] if size is None else size
    distance = cfg["distance_mm"] if distance_mm is None else distance_mm
    if centre is None or half_extent is None:
        lo, hi = head_box(np.asarray(mesh.vertices), config.PROFILES[config.ACTIVE_PROFILE]["head_crop"])
        # The head box ends at the neck line, which on some meshes sits at jaw level: frame a strip below
        # it too, or the chin is cut off (head_mm: the chin landmark fell outside the picture).
        lo = lo.copy()
        lo[1] -= cfg["below_neck_fraction"] * (hi[1] - lo[1])
        centre = (lo + hi) / 2
        half_extent = cfg["head_margin"] * (hi[1] - lo[1])
    centre = np.asarray(centre, dtype=float)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    fov = float(np.degrees(2 * np.arctan(half_extent / distance)))
    rays = scene.create_rays_pinhole(fov_deg=fov, center=centre.tolist(),
                                     eye=(centre + [0.0, 0.0, distance]).tolist(),
                                     up=[0.0, 1.0, 0.0], width_px=size, height_px=size)
    hit = scene.cast_rays(rays)
    t = hit["t_hit"].numpy()
    ok = np.isfinite(t)
    r = rays.numpy()
    points = np.where(ok[..., None], r[..., :3] + r[..., 3:] * np.where(ok, t, 0.0)[..., None], np.nan)

    # SMOOTH shading: the normal under each pixel is interpolated from the vertex normals of its triangle
    # (as every renderer does). With one flat normal per triangle, a little vertex noise made the picture
    # grainy and the detector lost the face in 1 of 5 noisy scans.
    smooth = o3d.geometry.TriangleMesh(mesh)
    smooth.compute_vertex_normals()
    vertex_normals, triangles = np.asarray(smooth.vertex_normals), np.asarray(smooth.triangles)
    corner = triangles[np.where(ok, hit["primitive_ids"].numpy().astype(np.int64), 0)]   # (H, W, 3) vertex ids
    uv = hit["primitive_uvs"].numpy()
    normals = ((1.0 - uv.sum(axis=-1, keepdims=True)) * vertex_normals[corner[..., 0]]
               + uv[..., :1] * vertex_normals[corner[..., 1]] + uv[..., 1:] * vertex_normals[corner[..., 2]])
    normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)

    # Lambert shading with a skin tone, light from the upper right (it brings out the face shape)
    light = np.asarray(cfg["lights"][0] if light is None else light, dtype=float)
    light = light / np.linalg.norm(light)
    shade = np.clip(0.25 + 0.75 * np.einsum("hwc,c->hw", normals, light), 0.0, 1.0)
    skin = np.asarray(cfg["skin_rgb"], dtype=float) / 255.0
    image = np.where(ok[..., None], shade[..., None] * skin, cfg["background"])

    # Open3D rows run bottom-up and columns run toward -X: flip both so it looks like a normal photo
    return FrontView(image=image[::-1, ::-1], points=points[::-1, ::-1], hit=ok[::-1, ::-1])


def sample_points(view, pixels):
    """3D points under continuous pixel positions (N, 2) = (x, y), pixel centres at +0.5.

    Bilinear between the 4 surrounding pixels, but only when all four hit the mesh and their 3D points
    are within config max_pixel_gap_mm (else the position is at a silhouette edge): then the nearest
    pixel is used, or NaN if that one misses the mesh too.
    """
    pixels = np.atleast_2d(np.asarray(pixels, dtype=float))
    h, w = view.hit.shape
    g = pixels - 0.5
    x0, y0 = np.floor(g[:, 0]).astype(int), np.floor(g[:, 1]).astype(int)
    fx, fy = g[:, 0] - x0, g[:, 1] - y0
    out = np.full((len(pixels), 3), np.nan)
    gap = config.LANDMARKS["max_pixel_gap_mm"]
    for k in range(len(pixels)):
        xs, ys = np.clip([x0[k], x0[k] + 1], 0, w - 1), np.clip([y0[k], y0[k] + 1], 0, h - 1)
        corners = view.points[np.ix_(ys, xs)].reshape(4, 3)        # (y0,x0) (y0,x1) (y1,x0) (y1,x1)
        wgt = np.array([(1 - fx[k]) * (1 - fy[k]), fx[k] * (1 - fy[k]), (1 - fx[k]) * fy[k], fx[k] * fy[k]])
        if np.isfinite(corners).all() and np.ptp(corners, axis=0).max() <= gap:
            out[k] = wgt @ corners
        else:
            near = int(np.argmax(wgt))
            if np.isfinite(corners[near]).all():
                out[k] = corners[near]
    # More than half a pixel outside the picture there is no pixel under the position (MediaPipe can place a
    # landmark outside it, e.g. a chin cut off at the bottom edge). The clipped corner indices above would
    # otherwise return the BORDER point: a wrong 3D point instead of NaN.
    outside = (pixels[:, 0] < -0.5) | (pixels[:, 0] > w + 0.5) | (pixels[:, 1] < -0.5) | (pixels[:, 1] > h + 0.5)
    out[outside] = np.nan
    return out


class LandmarkDetector:
    """MediaPipe Face Landmarker, loaded once (CPU). Needs models/face_landmarker.task."""

    def __init__(self, model_path=None):
        path = Path(config.LANDMARKS["model"] if model_path is None else model_path)
        if not path.exists():
            raise LandmarkError(
                f"MediaPipe model not found: {path}. Download face_landmarker.task into models/ "
                f"(url and sha256 in config.LANDMARKS; see docs/DETAILS.md, milestone 4).")
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        self._mp = mp
        conf = config.LANDMARKS["min_confidence"]
        self._landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            min_face_detection_confidence=conf, min_face_presence_confidence=conf))

    def close(self):
        """Release MediaPipe's native resources (otherwise they live until the process ends)."""
        self._landmarker.close()

    def detect(self, mesh, centre=None, half_extent=None):
        """Landmarks of one mesh as exact 3D points. Raises LandmarkError if no face is found or a
        wanted landmark does not land on the mesh.

        Framing was compared on both test heads (usable distances out of 10, jitter <= 3 mm): head box
        only 7, head box + a strip below the neck 8 (used), and a second pass re-framed tightly on the
        face found 6 (dropped: more code, worse)."""
        for light in config.LANDMARKS["render"]["lights"]:        # next light if no face was found
            view = render_front(mesh, centre, half_extent, light=light)
            rgb = np.ascontiguousarray((view.image * 255.0).round().astype(np.uint8))
            result = self._landmarker.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
            if result.face_landmarks:
                break
        else:
            raise LandmarkError("no face detected in the front render of this mesh (is it a head, prepared "
                                "with prepare_mesh: Y up, face along +Z? Reversed triangle winding also "
                                "renders as inverted shading)")
        h, w = view.hit.shape
        pixels = np.array([[p.x * w, p.y * h] for p in result.face_landmarks[0]])
        indices = config.PROFILES[config.ACTIVE_PROFILE]["landmarks"]["indices"]
        wanted = sample_points(view, pixels[list(indices.values())])
        points = dict(zip(indices, wanted))
        missing = [name for name, p in points.items() if not np.isfinite(p).all()]
        if missing:
            raise LandmarkError(f"landmark(s) {missing} do not land on the mesh surface")
        return Landmarks(points=points, pixels=pixels, view=view)


def _distance(p, a, b):
    return float(np.linalg.norm(p[a] - p[b]))


def _nose_tip_projection(p):
    """Signed distance of the nose tip from the plane through the eye corners and mouth corners
    (positive = in front). The 'front' direction is built from the face itself (right-to-left x up),
    not from the world axes, so the value does not depend on how the head is turned. Limit: a MIRRORED
    mesh flips its sign (a reflection reverses that cross product); prepare_mesh never mirrors."""
    corners = np.array([p[k] for k in ("eye_outer_right", "eye_outer_left", "mouth_right", "mouth_left")])
    centre = corners.mean(axis=0)
    normal = np.linalg.svd(corners - centre)[2][-1]
    right_to_left = p["eye_outer_left"] - p["eye_outer_right"]
    up = (p["eye_outer_right"] + p["eye_outer_left"]) / 2 - (p["mouth_right"] + p["mouth_left"]) / 2
    if np.dot(normal, np.cross(right_to_left, up)) < 0:
        normal = -normal
    return float(np.dot(p["nose_tip"] - centre, normal))


METRICS = {
    "inter_ocular_distance": lambda p: _distance(p, "eye_outer_right", "eye_outer_left"),
    "mouth_width": lambda p: _distance(p, "mouth_right", "mouth_left"),
    "nose_width": lambda p: _distance(p, "nose_wing_right", "nose_wing_left"),
    "nose_tip_projection": _nose_tip_projection,
    "nose_to_chin": lambda p: _distance(p, "nose_tip", "chin"),
}


def landmark_metrics(points):
    """{metric name: mm} for every metric of the face profile, from named 3D landmark points."""
    needed = config.PROFILES[config.ACTIVE_PROFILE]["landmarks"]["indices"]
    missing = [n for n in needed if n not in points or not np.isfinite(points[n]).all()]
    if missing:
        raise LandmarkError(f"landmark(s) {missing} are missing or not finite")
    return {name: METRICS[name](points) for name in config.PROFILES[config.ACTIVE_PROFILE]["landmark_metrics"]}
