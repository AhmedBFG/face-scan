"""Where to put test bumps on a FACE (face-specific, unlike bumps.py and harness.py).

Positions come from the head's own proportions and from its shape, not from fixed
millimeter offsets, so they work on heads of any size. Every site is snapped onto a
real surface vertex. Needs a prepared mesh (Y up, face along +Z, millimeters).
"""

import numpy as np
from scipy.signal import find_peaks

import config
from src.core.alignment import head_box, points_in_boxes, region_boxes
from src.core.orientation import find_nose_tip


def cheek_points(vertices, up_axis="y"):
    """Two surface points on the cheeks (-x side, +x side) for placing a simulated
    bump and dent, found from the head's own proportions instead of fixed mm offsets
    so they work on heads of any size: from the nose tip, move sideways by 0.58 of the
    head half-width, down by 0.057 of the head height and back by 0.21 of its depth
    (proportions of the hand-chosen spot on head_mm.ply), then snap to the nearest
    vertex. Returns (neg_x_point, pos_x_point, snap_distance_mm)."""
    v = np.asarray(vertices)
    _, nose, _ = find_nose_tip(v, up_axis)
    lo, hi = head_box(v, config.PROFILES[config.ACTIVE_PROFILE]["head_crop"])
    half_width, height, depth = (hi[0] - lo[0]) / 2, hi[1] - lo[1], hi[2] - lo[2]
    snapped, worst = [], 0.0
    for side in (-1, +1):
        want = nose + np.array([side * 0.58 * half_width, -0.057 * height, -0.21 * depth])
        d = np.linalg.norm(v - want, axis=1)
        snapped.append(v[int(np.argmin(d))])
        worst = max(worst, float(d.min()))
    return snapped[0], snapped[1], worst


def find_chin(vertices, nose, head_depth_mm):
    """Chin point on the mid-line, from the front profile below the nose.

    Walking down the mid-line from the nose tip the front surface goes: nose, upper lip
    (small bump), mouth (dip), chin (bump), then under the chin back into the neck. So
    the chin is the LOWEST noticeable local maximum of the front-most depth (z) of the
    mid-line vertices, in a window below the nose of 0.45 x head depth. If no bump is
    found (very smooth mesh) we fall back to 0.3 x head depth below the nose.
    """
    v = np.asarray(vertices)
    half_width = np.abs(v[:, 0]).max()
    mid = v[np.abs(v[:, 0]) < 0.06 * half_width]
    y_top, y_bottom = nose[1] - 4.0, nose[1] - 0.45 * head_depth_mm
    edges = np.arange(y_bottom, y_top, 2.0)
    zs, ys = [], []
    for y0 in edges:
        sl = mid[(mid[:, 1] >= y0) & (mid[:, 1] < y0 + 2.0)]
        if len(sl):
            zs.append(sl[:, 2].max())
            ys.append(y0 + 1.0)
    chin_y = nose[1] - 0.3 * head_depth_mm
    if len(zs) >= 5:
        # prominence 2.5 mm: lips and chin stand out of the profile by more than that
        peaks, _ = find_peaks(np.asarray(zs), prominence=2.5)
        if len(peaks):
            chin_y = ys[int(peaks[0])]          # edges ascend, so peaks[0] is the lowest
    want = np.array([0.0, chin_y, nose[2] - 0.15 * head_depth_mm])
    # nearest mid-line vertex in (y, z): the chin point itself, not a neighbour on the cheek
    cand = mid[np.abs(mid[:, 1] - chin_y) < 3.0]
    if len(cand):
        return cand[int(np.argmax(cand[:, 2]))]
    return v[int(np.argmin(np.linalg.norm(v - want, axis=1)))]


def face_sites(vertices, up_axis="y"):
    """Four test sites on a face: {name: surface point}, plus {name: inside a stable region}.

    right cheek / left cheek  (-x / +x, +x = the subject's left for an un-mirrored mesh)
    chin                      on the mid-line, low on the face
    forehead (stable area)    centre of the forehead stable region: a change here sits on
                              the very area used for alignment, so it tests whether the
                              alignment gets pulled by the change it should be measuring.
    """
    v = np.asarray(vertices)
    profile = config.PROFILES[config.ACTIVE_PROFILE]
    _, nose, _ = find_nose_tip(v, up_axis)
    lo, hi = head_box(v, profile["head_crop"])
    right, left, _ = cheek_points(v, up_axis)
    chin = find_chin(v, nose, hi[2] - lo[2])

    boxes = region_boxes(v, profile)
    fore_mask = points_in_boxes(v, {"forehead": boxes["forehead"]})
    fore_pts = v[fore_mask]
    forehead = fore_pts[int(np.argmin(np.linalg.norm(fore_pts - fore_pts.mean(axis=0), axis=1)))]

    sites = {"right cheek": right, "left cheek": left, "chin": chin, "forehead (stable area)": forehead}
    in_stable = {name: bool(points_in_boxes(p[None, :], boxes)[0]) for name, p in sites.items()}
    return sites, in_stable
