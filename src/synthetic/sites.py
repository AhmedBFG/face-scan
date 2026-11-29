"""Where to put test bumps on a FACE (face-specific, unlike bumps.py and harness.py).

Positions come from the head's own proportions and from its shape, not from fixed
millimeter offsets, so they work on heads of any size. Every site is snapped onto a
real surface vertex. Needs a prepared mesh (Y up, face along +Z, millimeters).
"""

import numpy as np

import config
from src.core.alignment import head_box, points_in_boxes, region_boxes
from src.core.orientation import find_nose_tip


def cheek_points(vertices, up_axis="y"):
    """Two surface points on the cheeks (-x side, +x side) for placing a simulated
    bump and dent, found from the head's own proportions instead of fixed mm offsets
    so they work on heads of any size: from the nose tip, move sideways, down and back by
    fractions of the head half-width / height / depth (config PROFILES face sites cheek),
    then snap to the nearest vertex. Returns (neg_x_point, pos_x_point, snap_distance_mm)."""
    v = np.asarray(vertices)
    profile = config.PROFILES[config.ACTIVE_PROFILE]
    c = profile["sites"]["cheek"]
    _, nose, _ = find_nose_tip(v, up_axis)
    lo, hi = head_box(v, profile["head_crop"])
    half_width, height, depth = (hi[0] - lo[0]) / 2, hi[1] - lo[1], hi[2] - lo[2]
    snapped, worst = [], 0.0
    for side in (-1, +1):
        want = nose + np.array([side * c["sideways"] * half_width, -c["down"] * height, -c["back"] * depth])
        d = np.linalg.norm(v - want, axis=1)
        snapped.append(v[int(np.argmin(d))])
        worst = max(worst, float(d.min()))
    return snapped[0], snapped[1], worst


def _midline_profile(v, half_width, y_top, y_bottom, step, slab_frac, z_min):
    """Front-most depth z of the mid-line slab in y-bins from y_bottom up to y_top.

    Returns (bin centres y, front-most z per bin, slab vertices). Empty bins give NaN.
    The slab is the vertices with |x| < slab_frac * half_width (a strip down the middle) and
    z > z_min, i.e. only the FRONT of the head: on a sparse mesh a bin can hold no front vertex,
    and without this filter "front-most" would pick a vertex from the back of the head at the
    same height and invent a cliff.
    """
    slab = v[(np.abs(v[:, 0]) < slab_frac * half_width) & (v[:, 2] > z_min)]
    ys, zs = [], []
    for y0 in np.arange(y_bottom, y_top, step):
        sl = slab[(slab[:, 1] >= y0) & (slab[:, 1] < y0 + step)]
        ys.append(y0 + step / 2)
        zs.append(sl[:, 2].max() if len(sl) else np.nan)
    return np.asarray(ys), np.asarray(zs), slab, step


def _best_profile(v, half_width, y_top, y_bottom, depth_mm, z_min, cfg):
    """Narrowest strip and finest bins that give a nearly gap-free profile of the face part
    (from the nose down cfg face_part_depth x depth). A dense mesh gets 2 mm bins in a thin strip;
    a sparse mesh (few vertices per 2 mm) automatically gets wider bins/strip instead of a profile
    full of holes that would look like the end of the mesh."""
    prof = None
    for slab_frac in cfg["strip_fractions"]:
        for step in cfg["bin_mm"]:
            prof = _midline_profile(v, half_width, y_top, y_bottom, step, slab_frac, z_min)
            face_part = prof[0] > y_top - cfg["face_part_depth"] * depth_mm
            if face_part.any() and np.isnan(prof[1][face_part]).mean() <= cfg["max_empty_fraction"]:
                return prof
    return prof            # coarsest setting; the caller falls back to a guess if still unusable


def find_chin(vertices, nose, head_depth_mm, head_half_width_mm):
    """Chin point on the mid-line, found from the UNDER-CHIN EDGE. Returns (point, info).

    Why not "the lowest bump of the profile": a bump finder stops at the lips (it did, on
    female_head) because the chin is only a weak bump with a receding pad. What every face
    has is the edge under the chin: going down the mid-line, the front-most surface suddenly
    falls back toward the neck. So:
      1. Build the front profile z(y) of the mid-line below the nose (bins and strip width
         adapt to the mesh density, see _best_profile).
      2. Scan downward from `start_below_nose` (skips the nose underside, whose drop is only
         ~15 mm) for the first place where the profile falls by more than `drop_fraction` x
         head depth within `window_mm`. A stretch of empty bins of at least `gap_mm` (a mesh
         that is cut off under the chin) counts as that edge too. The edge is placed at the
         single largest step inside that window.
      3. The chin site is `pad_above_edge` x depth ABOVE the edge: the centre of the chin pad
         (about 20 mm for a real head) and not its sharp lower rim. Take the most forward
         mid-line vertex there.
    All numbers are in config PROFILES face sites chin, as fractions of the head depth, so the
    method does not depend on scale. info["found"] is False when no edge is found or the result
    is implausible (outside `plausible_below_nose`); the site is then a proportion-based GUESS
    (`guess_below_nose`) and callers should say so.
    """
    c = config.PROFILES[config.ACTIVE_PROFILE]["sites"]["chin"]
    v = np.asarray(vertices)
    D = head_depth_mm
    ys, zs, slab, step = _best_profile(v, head_half_width_mm, nose[1] - c["nose_margin"] * D,
                                       nose[1] - c["search_depth"] * D, D,
                                       z_min=nose[2] - c["front_depth"] * D, cfg=c)
    threshold, window = c["drop_fraction"] * D, max(2, int(round(c["window_mm"] / step)))
    start_y = nose[1] - c["start_below_nose"] * D

    edge_y, info = None, {"found": False, "method": "guess"}
    for i in range(len(ys) - 1, window - 1, -1):              # downward from the nose
        if ys[i] > start_y or np.isnan(zs[i]):
            continue
        below = zs[i - window:i]
        gap = np.isnan(below).sum() * step >= c["gap_mm"]
        valid = ~np.isnan(below)
        drop = zs[i] - below[valid].min() if valid.any() else np.inf
        if gap or drop >= threshold:
            if gap:
                edge_y = ys[i]
            else:
                seg = zs[i - window:i + 1]
                steps = np.diff(seg)                           # change per bin, going up the segment
                steps = np.where(np.isnan(steps), -np.inf, steps)
                edge_y = ys[i - window + int(np.argmax(steps))]
            break

    if edge_y is not None:
        chin_y = edge_y + c["pad_above_edge"] * D
        lo_pl, hi_pl = c["plausible_below_nose"]
        if lo_pl * D <= nose[1] - chin_y <= hi_pl * D:
            info = {"found": True, "method": "under-chin edge", "edge_y": float(edge_y)}
        else:
            edge_y = None
    if edge_y is None:
        chin_y = nose[1] - c["guess_below_nose"] * D

    reach = max(c["reach_mm"], 1.5 * step)
    cand = slab[np.abs(slab[:, 1] - chin_y) < reach]
    if len(cand):
        return cand[int(np.argmax(cand[:, 2]))], info
    want = np.array([0.0, chin_y, nose[2] - c["guess_front"] * D])   # empty strip: nearest vertex to the target
    info = {"found": False, "method": "guess"}
    return v[int(np.argmin(np.linalg.norm(v - want, axis=1)))], info


def face_sites_with_notes(vertices, up_axis="y"):
    """Four test sites on a face: ({name: surface point}, {name: inside a stable region}, notes).

    right cheek / left cheek  (-x / +x, +x = the subject's left for an un-mirrored mesh)
    chin                      centre of the chin pad on the mid-line (see find_chin)
    top of head (stable area) centre of the "forehead" stable region (the top-front of the
                              skull): a change here sits on the very area used for alignment, so it
                              tests whether the alignment gets pulled by the change it should measure.
    notes: plain-language warnings for anything that was a guess (empty when all is well).
    """
    v = np.asarray(vertices)
    profile = config.PROFILES[config.ACTIVE_PROFILE]
    _, nose, _ = find_nose_tip(v, up_axis)
    lo, hi = head_box(v, profile["head_crop"])
    right, left, snap = cheek_points(v, up_axis)
    chin, chin_info = find_chin(v, nose, hi[2] - lo[2], (hi[0] - lo[0]) / 2)

    boxes = region_boxes(v, profile)
    fore_mask = points_in_boxes(v, {"forehead": boxes["forehead"]})
    fore_pts = v[fore_mask]
    top = fore_pts[int(np.argmin(np.linalg.norm(fore_pts - fore_pts.mean(axis=0), axis=1)))]

    sites = {"right cheek": right, "left cheek": left, "chin": chin, "top of head (stable area)": top}
    in_stable = {name: bool(points_in_boxes(p[None, :], boxes)[0]) for name, p in sites.items()}
    notes = []
    if not chin_info["found"]:
        notes.append("The under-chin edge was not found, so the chin site is a proportion-based guess; "
                     "check where marker 3 sits.")
    if snap > 15:
        notes.append(f"The cheek sites were {snap:.0f} mm from the nearest vertex; check marker 1 and 2.")
    return sites, in_stable, notes


def face_regions(vertices, up_axis="y"):
    """Centres of the named face regions ({name: point}) and the notes of face_sites_with_notes: the four
    test sites under their reading names plus the nose tip. The report names a change after the nearest
    of these and splits the face into regions around them (surface_stats.region_labels)."""
    sites, _, notes = face_sites_with_notes(vertices, up_axis)
    centres = {name.split(" (")[0].replace("top of head", "top of the head"): p for name, p in sites.items()}
    centres["nose"] = find_nose_tip(np.asarray(vertices), up_axis)[1]
    return centres, notes


def face_sites(vertices, up_axis="y"):
    """(sites, in_stable) of face_sites_with_notes, for callers that do not need the notes."""
    sites, in_stable, _ = face_sites_with_notes(vertices, up_axis)
    return sites, in_stable
