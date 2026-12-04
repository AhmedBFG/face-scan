"""Rigid ICP alignment of two scans, driven by "stable regions".

Why stable regions: if we aligned on the whole surface, a real change (swelling,
weight loss) would pull the alignment toward itself and partly hide itself. By
fitting only on regions that should not change (forehead, ears) the remaining
difference is attributed to real change. Which regions count is data (the
`profile` dict from config.py); this module has no face-specific code.

Pipeline (source -> target; `transform` maps source onto target):
 1. Coarse start: move the top of the source's head onto the target's, no rotation
    (prepared meshes share the same axes). ICP is a LOCAL method: with a start that
    is off by tens of mm it converges to a wrong answer, so it needs this start.
 2. Crop to the head (drop the shoulders), compute the head box on the TARGET and
    turn the profile's fractions into boxes in mm.
 3. Take target points inside the boxes and source points inside the same boxes
    (grown by a margin because the source pose is still approximate).
 4. Point-to-plane ICP on those points, voxel-downsampled. Point-to-plane
    converges faster and more accurately than point-to-point on smooth surfaces,
    because points may slide along the surface.
 5. Repeat 3-4 with the refined pose so the source selection is exact.

 6. Alarm: if the final residual on the exact stable regions is too large (or too few
    points match), raise ValueError("alignment failed ...") instead of returning a wrong
    transform that would turn into a heatmap full of fake changes.

Limits: assumes both scans are prepared (same axes) and start within ICP's reach of each
other in rotation (tested to 20 degrees); needs enough overlap in the stable regions;
regions are fractions of the head box so they are only as good as the crop.
"""

from dataclasses import dataclass

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

import config
from src.core.orientation import find_neck_height

AXES = "xyz"


@dataclass
class AlignmentResult:
    transform: np.ndarray    # 4x4, maps source coordinates onto target coordinates
    rmse_mm: float           # alignment residual: RMS distance of the source's stable-region
                             # vertices to the nearest target stable-region vertex, full
                             # resolution. This is the number the quality check should use.
    fitness: float           # share of those vertices within max_correspondence_distance
    icp_inlier_rmse_mm: float  # Open3D's own RMSE; inflated (see icp_align), diagnostic only
    n_source_points: int
    n_target_points: int


# ----------------------------------------------------------------------------
# Stable regions
# ----------------------------------------------------------------------------
def head_box(vertices, crop):
    """Bounding box (min, max) of the head part of a bust.

    `crop` is {"axis", "min_fraction"} from the profile. Vertices lower than
    min_fraction of the full height along that axis (e.g. shoulders) are ignored
    so the region fractions refer to the head only.
    """
    a = AXES.index(crop["axis"])
    lo, hi = vertices[:, a].min(), vertices[:, a].max()
    cut = lo + crop["min_fraction"] * (hi - lo)
    if crop.get("method") == "neck":
        try:
            cut = find_neck_height(vertices, crop["axis"], search=config.PREPARE["neck_search_fraction"])
        except ValueError:
            pass  # too few vertices to find a neck: fall back to the fixed fraction
    head = vertices[vertices[:, a] >= cut]
    return head.min(axis=0), head.max(axis=0)


def region_boxes(vertices, profile):
    """Turn the profile's fractional regions into {name: (min_xyz, max_xyz)} in mm."""
    bmin, bmax = head_box(vertices, profile["head_crop"])
    size = bmax - bmin
    boxes = {}
    for name, fr in profile["stable_regions"].items():
        lo = np.array([bmin[i] + fr[i][0] * size[i] for i in range(3)])
        hi = np.array([bmin[i] + fr[i][1] * size[i] for i in range(3)])
        boxes[name] = (lo, hi)
    return boxes


def points_in_boxes(points, boxes, margin_mm=0.0):
    """Boolean mask of points inside ANY box (each box grown by margin_mm)."""
    mask = np.zeros(len(points), dtype=bool)
    for lo, hi in boxes.values():
        mask |= np.all((points >= lo - margin_mm) & (points <= hi + margin_mm), axis=1)
    return mask


# ----------------------------------------------------------------------------
# Coarse start
# ----------------------------------------------------------------------------
def coarse_transform(source_pts, target_pts, band_mm):
    """Start guess: no rotation, just move the top of the source's head onto the target's.

    Both scans come out of prepare_mesh with the same axes (Y up, face along +Z), so a
    rotation guess is not needed. The earlier version matched the principal axes (PCA) of the
    whole cloud, which breaks as soon as the two scans end at different heights (more or
    less chest): at a 40% difference the result was 173 degrees off, on the female head
    already at 20%. The top of the head is the same part of the head in every scan.
    shortcut: needs prepared (same-axes) meshes and a start rotation within ICP's reach
    (tested to 20 degrees); upgrade to a feature-based start if scans arrive turned further.
    """
    def top_centroid(p):
        return p[p[:, 1] >= p[:, 1].max() - band_mm].mean(axis=0)

    T = np.eye(4)
    T[:3, 3] = top_centroid(target_pts) - top_centroid(source_pts)
    return T


# ----------------------------------------------------------------------------
# ICP
# ----------------------------------------------------------------------------
def _cloud(points, normals=None):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points)
    if normals is not None:
        pc.normals = o3d.utility.Vector3dVector(normals)
    return pc


def icp_align(source_mesh, target_mesh, profile=None, icp_cfg=None):
    """Align `source_mesh` onto `target_mesh` using only the profile's stable regions.

    Meshes are not modified. Apply the returned transform with
    `source_mesh.transform(result.transform)` (on a copy) to get the aligned scan.
    """
    profile = config.PROFILES[config.ACTIVE_PROFILE] if profile is None else profile
    cfg = {**config.ICP, **(icp_cfg or {})}      # an override may list only the keys it changes

    sv = np.asarray(source_mesh.vertices)
    tv = np.asarray(target_mesh.vertices)
    tn = np.asarray(target_mesh.vertex_normals)

    T = coarse_transform(sv, tv, cfg["start_band_mm"])

    boxes = region_boxes(tv, profile)
    t_mask = points_in_boxes(tv, boxes)
    if t_mask.sum() < cfg["min_region_points"]:
        raise ValueError("Too few target points in the stable regions; check the crop "
                         "and region fractions in config.py")
    target_pc = _cloud(tv[t_mask], tn[t_mask]).voxel_down_sample(cfg["voxel_size"])

    result = None
    for _ in range(cfg["refine_rounds"]):
        # Where the source points currently sit in the target frame.
        moved = sv @ T[:3, :3].T + T[:3, 3]
        s_mask = points_in_boxes(moved, boxes, margin_mm=cfg["region_margin_mm"])
        if s_mask.sum() < cfg["min_region_points"]:
            raise ValueError("alignment failed: too few source points in the stable regions "
                             "after the start guess (are both scans prepared and the same way up?)")
        # Select in the ORIGINAL source frame; ICP then refines on top of T.
        source_pc = _cloud(sv[s_mask]).voxel_down_sample(cfg["voxel_size"])
        result = o3d.pipelines.registration.registration_icp(
            source_pc, target_pc, cfg["max_correspondence_distance"], T,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=cfg["max_iterations"]))
        T = np.asarray(result.transformation)

    # Quality numbers. Open3D's inlier_rmse/fitness are computed on the margin-grown,
    # voxel-downsampled source set: points near a region edge can only match the edge
    # of the target region (up to max_correspondence_distance away), so an EXACT copy
    # scores ~1.5 mm and fitness ~0.6. That would trip the quality thresholds in
    # config.QUALITY for perfect alignments. So we re-measure with zero margin and all
    # vertices: source vertices inside the stable boxes vs target stable vertices.
    # (Nearest-vertex distance still includes ~0.2 mm of mesh-sampling discretization.)
    moved = sv @ T[:3, :3].T + T[:3, 3]
    exact = points_in_boxes(moved, boxes)
    if exact.sum() < cfg["min_region_points"]:
        raise ValueError("alignment failed: too few source points inside the stable regions after ICP")
    d = cKDTree(tv[t_mask]).query(moved[exact])[0]
    rmse = float(np.sqrt((d ** 2).mean()))
    fitness = float((d <= cfg["max_correspondence_distance"]).mean())
    # The quality check (milestone 5) must turn this exception into its alignment "fail" verdict:
    # it is raised at the same limit, so only the warn band (rmse below the fail limit) is reachable.
    max_rmse, min_fit = config.QUALITY["max_alignment_rmse_mm_fail"], cfg["min_fitness"]
    if rmse > max_rmse or fitness < min_fit:
        # each value next to its own limit, and which one failed: from "residual 5.64 mm, fitness 0.81 (limits 2.5 mm
        # / 0.8)" the language model said the fitness was outside the 2.5 mm limit too (12-04 run)
        bad = " and ".join(n for n, b in (("residual", rmse > max_rmse), ("fitness", fitness < min_fit)) if b)
        raise ValueError(f"alignment failed on the {bad}: residual {rmse:.2f} mm (fail above {max_rmse:g} mm), "
                         f"fitness {fitness:.2f} (fail below {min_fit:g}); "
                         "the scans are too different in pose or crop to line up")

    return AlignmentResult(
        transform=T,
        rmse_mm=rmse,
        fitness=fitness,
        icp_inlier_rmse_mm=float(result.inlier_rmse),
        n_source_points=len(source_pc.points),
        n_target_points=len(target_pc.points),
    )


def transform_error(estimated, expected, points):
    """Compare two rigid transforms: (rotation error in degrees, mean point error in mm).

    The rotation error is the angle of R_est @ R_exp^T. The point error is the mean
    distance between the points moved by each transform; unlike a raw translation
    difference it does not depend on where the origin is.
    """
    dR = estimated[:3, :3] @ expected[:3, :3].T
    angle = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1.0, 1.0)))
    a = points @ estimated[:3, :3].T + estimated[:3, 3]
    b = points @ expected[:3, :3].T + expected[:3, 3]
    return float(angle), float(np.linalg.norm(a - b, axis=1).mean())
