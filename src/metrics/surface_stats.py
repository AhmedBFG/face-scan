"""Summary statistics of a signed-distance field, for the whole surface and per region.

distance_stats: numbers for the whole field. Only valid vertices are used; invalid ones (no
counterpart on the reference) are reported as a fraction so the reader knows how much was compared.
vertex_areas / region_labels / region_change: area, peak change and VOLUME of the change per named
region. Nothing here knows about faces: the region centres come from the caller (for a face,
src/synthetic/sites.face_regions).
"""

import numpy as np

REST = "rest of the head"


def vertex_areas(vertices, triangles):
    """Surface area (mm2) each vertex stands for: a third of every triangle it belongs to.

    Why: a signed distance d (mm) at a vertex that stands for A mm2 of surface is a thin slab of
    d * A mm3, so sum(d * A) over a patch is the volume between the two surfaces there."""
    v, t = np.asarray(vertices), np.asarray(triangles)
    tri = 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    areas = np.zeros(len(v))
    for k in range(3):
        np.add.at(areas, t[:, k], tri / 3.0)
    return areas


def region_labels(vertices, centres, reach_mm):
    """Region name of every vertex: the nearest of `centres` ({name: point}), or REST when all of
    them are further than reach_mm.
    shortcut: straight-line distance, so a region can reach round a corner (the nose region touches
    the eyes); upgrade to distances along the surface if regions must follow the anatomy."""
    names = list(centres)
    d = np.stack([np.linalg.norm(np.asarray(vertices) - np.asarray(centres[n]), axis=1) for n in names])
    labels = np.array(names, dtype=object)[d.argmin(axis=0)]
    labels[d.min(axis=0) > reach_mm] = REST
    return labels


def region_change(field_mm, areas_mm2, labels, floor_mm=None):
    """One row per region (in first-seen order of `labels`, REST last) of a SMOOTHED signed field:

    area_cm2               surface of the region
    peak_outward_mm / peak_inward_mm   strongest change each way (inward as a positive size)
    changed_area_cm2       surface where |change| is above the noise floor
    outward_ml / inward_ml volume of the change above the floor: sum(d * area) over those vertices
                           (1 ml = 1000 mm3). Counting only above the floor keeps the noise out, at
                           the price of missing the faint rim of a change (measured in volume_figure).
    Without a floor the last three are None: noise of either sign would be added up as volume."""
    d, a, labels = np.asarray(field_mm, dtype=float), np.asarray(areas_mm2, dtype=float), np.asarray(labels)
    names = [n for n in dict.fromkeys(labels) if n != REST] + ([REST] if (labels == REST).any() else [])
    rows = []
    for name in names:
        m = labels == name
        dm, am = d[m], a[m]
        row = {"region": name, "area_cm2": round(float(am.sum()) / 100, 1),
               "peak_outward_mm": round(float(max(dm.max(), 0.0)), 2),
               "peak_inward_mm": round(float(max(-dm.min(), 0.0)), 2),
               "changed_area_cm2": None, "outward_ml": None, "inward_ml": None}
        if floor_mm is not None:
            out, inw = dm > floor_mm, dm < -floor_mm
            row["changed_area_cm2"] = round(float(am[out | inw].sum()) / 100, 1)
            row["outward_ml"] = round(float((dm[out] * am[out]).sum()) / 1000, 2)
            row["inward_ml"] = round(abs(float((dm[inw] * am[inw]).sum())) / 1000, 2)   # abs: no "-0.00" when empty
        rows.append(row)
    return rows


def distance_stats(signed_mm, outward_threshold_mm=0.0):
    """Return a dict of summary numbers for a signed-distance array (NaN = invalid).

    mean_mm        signed mean; near 0 when outward and inward change cancel
    mean_abs_mm    average size of the change regardless of direction
    rms_mm         root mean square; weights large deviations more
    p95_abs_mm     95th percentile of |d|; robust "worst case" without single outliers
    max_outward_mm / max_inward_mm   extremes (inward is reported as a positive size)
    frac_outward / frac_inward       share of valid vertices beyond +-threshold
    valid_fraction share of vertices that had a counterpart on the reference
    """
    d = np.asarray(signed_mm, dtype=float)
    ok = ~np.isnan(d)
    v = d[ok]
    if v.size == 0:
        raise ValueError("No valid distances to summarise")
    t = outward_threshold_mm
    return {
        "mean_mm": float(v.mean()),
        "mean_abs_mm": float(np.abs(v).mean()),
        "rms_mm": float(np.sqrt((v ** 2).mean())),
        "p95_abs_mm": float(np.percentile(np.abs(v), 95)),
        "max_outward_mm": float(max(v.max(), 0.0)),
        "max_inward_mm": float(max(-v.min(), 0.0)),
        "frac_outward": float((v > t).mean()),
        "frac_inward": float((v < -t).mean()),
        "valid_fraction": float(ok.mean()),
    }
