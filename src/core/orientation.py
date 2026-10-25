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
(src/viewer/check_orientation.py); the limits are listed in the README.
"""

import numpy as np
from scipy.spatial import cKDTree

AXES = "xyz"


def detect_face_direction(vertices, up_axis="y", neighbourhood_mm=30.0):
    """Return (direction, nose_point, scores).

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

    best = max(scores, key=scores.get)
    return best, points[best], scores
