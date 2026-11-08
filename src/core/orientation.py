"""Find which way a head scan faces, from geometry alone.

Why: the stable regions in config.py are defined on the head box, and the
face-direction is needed to tell front from back. The file format does not say
which axis points out of the face, so we infer it instead of assuming it.

Idea: the nose tip is the most protruding point of the face. It lies on the
mid-line (symmetry plane) and sticks out beyond the surface around it. Other
extreme points (ears, shoulders, back of the head) are either off the mid-line
or broad and flat. So for each of the 4 horizontal directions (+-X, +-Z when Y is
up) we take the extreme vertex and score it by

    score = protrusion * (1 - off_midline)

protrusion   how far the point sticks out beyond the median depth of the vertices
             within `neighbourhood_mm` of it (a nose is a spike, a shoulder is not)
off_midline  its distance from the mid-plane along the other horizontal axis,
             divided by the half-width of the mesh along that axis (0..1)

This is a heuristic. The result must still be confirmed visually
(src/viewer/view_mesh.py --nose); the limits are listed in the README.
"""

import numpy as np
from scipy.spatial import cKDTree

AXES = "xyz"


def detect_face_direction(vertices, up_axis="y", neighbourhood_mm=30.0):
    """Return (direction, nose_point, scores).

    NEEDS A HEAD-ONLY POINT SET. On a whole bust the back of the shoulders can win over the
    nose (it did on female_head). For a complete mesh call find_nose_tip, which drops the
    part below the neck first.

    direction  string like "+z": sign and axis the face looks along
    nose_point the vertex that won (candidate nose tip), shape (3,)
    scores     dict direction -> score, so the margin of the win can be inspected
    """
    v = np.asarray(vertices, dtype=float)
    up = AXES.index(up_axis)
    horizontal = [a for a in range(3) if a != up]
    tree = cKDTree(v)

    scores, points = {}, {}
    for a in horizontal:
        other = [h for h in horizontal if h != a][0]
        half_width = max(np.abs(v[:, other]).max(), 1e-9)
        for sign in (+1, -1):
            idx = int(np.argmax(sign * v[:, a]))
            p = v[idx]
            neighbours = tree.query_ball_point(p, neighbourhood_mm)
            depth = sign * v[neighbours, a]
            protrusion = sign * p[a] - np.median(depth)
            off_midline = min(abs(p[other]) / half_width, 1.0)
            name = ("+" if sign > 0 else "-") + AXES[a]
            scores[name] = float(protrusion * (1.0 - off_midline))
            points[name] = p

    # Pick the AXIS first, then the sign. Ears (and shoulders) come as left/right pairs
    # with similar scores, so +x and -x nearly cancel; the nose has no twin at the back
    # of the head, so its axis shows a large difference between + and -.
    asym = {AXES[a]: abs(scores["+" + AXES[a]] - scores["-" + AXES[a]]) for a in horizontal}
    axis = max(asym, key=asym.get)
    best = ("+" if scores["+" + axis] >= scores["-" + axis] else "-") + axis
    return best, points[best], scores


def face_confidence(scores):
    """How clearly one horizontal axis is the facing axis: the asymmetry |s+ - s-| of the
    best axis divided by that of the other one. Near 1 = could be either (uncertain)."""
    axes = {k[1] for k in scores}
    asym = sorted((abs(scores["+" + a] - scores["-" + a]) for a in axes), reverse=True)
    return float(asym[0] / max(asym[1], 1e-9))


def _cross_section_area(points, horizontal):
    """Rough area of a slice: product of the (1%..99%) extents along the two
    horizontal axes. Percentiles instead of min/max so a stray vertex or an ear tip
    does not decide the result."""
    lo, hi = np.percentile(points[:, horizontal], [1, 99], axis=0)
    return float(np.prod(hi - lo))


def detect_up(vertices, search=(0.25, 0.70)):
    """Guess the up axis and its sign for a head-and-shoulders scan.

    Axis: the longest bounding-box extent. A bust is taller than it is wide or deep;
    this fails for a bare head without neck (depth can win), so callers must allow
    an override.
    Sign: try both. For each, find the neck (narrowest slice in the middle of the
    height) and compare the largest slice below it with the largest slice above it.
    With the right sign the shoulders (below) are bigger than the head (above). Just
    comparing the two ends of the mesh does not work: a bust that tapers off at the
    bottom (like head_mm.ply) has a smaller bottom cross-section than the head.
    Returns (axis_letter_with_sign, confidence) like ("+z", 2.9); confidence is the
    ratio between the winning and the losing sign's shoulder/head ratio (near 1 =
    unreliable).
    """
    v = np.asarray(vertices, dtype=float)
    a = int(np.argmax(np.ptp(v, axis=0)))
    horizontal = [h for h in range(3) if h != a]
    score = {}
    for sign in (+1, -1):
        w = v.copy()
        w[:, a] *= sign
        neck = find_neck_height(w, AXES[a], search=search)
        score[sign] = (_max_slice_area(w[w[:, a] < neck], a, horizontal)
                       / max(_max_slice_area(w[w[:, a] >= neck], a, horizontal), 1e-9))
    best = +1 if score[+1] >= score[-1] else -1
    return ("+" if best > 0 else "-") + AXES[a], score[best] / max(score[-best], 1e-9)


def _max_slice_area(points, axis, horizontal, n_bins=20):
    """Largest cross-section area among n_bins slices along `axis` (slices with
    fewer than 30 vertices are skipped as unreliable)."""
    if len(points) < 30:
        return 0.0
    edges = np.linspace(points[:, axis].min(), points[:, axis].max(), n_bins + 1)
    best = 0.0
    for e0, e1 in zip(edges[:-1], edges[1:]):
        s = points[(points[:, axis] >= e0) & (points[:, axis] <= e1)]
        if len(s) >= 30:
            best = max(best, _cross_section_area(s, horizontal))
    return best


def find_neck_height(vertices, up_axis, search=(0.25, 0.70), n_bins=40):
    """Height (coordinate along up_axis) of the neck: the narrowest slice between
    the shoulders and the head.

    Slices the mesh along the up axis and takes the minimum of the smoothed
    cross-section area inside the search window (fractions of the total height, so
    the shoulders at the bottom and the top of the head are excluded). Everything
    above this height is "the head", which is what the nose test and the stable
    regions refer to. Needs up_axis to point up already.
    """
    v = np.asarray(vertices, dtype=float)
    a = AXES.index(up_axis)
    horizontal = [h for h in range(3) if h != a]
    lo, hi = v[:, a].min(), v[:, a].max()
    edges = np.linspace(lo + search[0] * (hi - lo), lo + search[1] * (hi - lo), n_bins + 1)
    areas, centres = [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        s = v[(v[:, a] >= e0) & (v[:, a] < e1)]
        if len(s) >= 30:
            areas.append(_cross_section_area(s, horizontal))
            centres.append(0.5 * (e0 + e1))
    if len(areas) < 5:
        raise ValueError("Not enough vertices to locate the neck")
    smooth = np.convolve(areas, np.ones(3) / 3, mode="same")
    smooth[0], smooth[-1] = np.inf, np.inf     # ignore the window edges (convolution artefact)
    return float(centres[int(np.argmin(smooth))])


def find_nose_tip(vertices, up_axis="y", search=(0.25, 0.70)):
    """Nose-tip test on the HEAD only (everything above the neck).

    Running the test on a whole bust can pick the back of the shoulders instead of
    the nose (it happened on female_head), so the part below the neck is dropped
    first. Returns (direction, nose_point, scores) like detect_face_direction.
    """
    v = np.asarray(vertices, dtype=float)
    a = AXES.index(up_axis)
    head = v[v[:, a] >= find_neck_height(v, up_axis, search=search)]
    return detect_face_direction(head, up_axis)
