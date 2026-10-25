"""Summary statistics of a signed-distance field.

Minimal version for milestone 2 (enough to put numbers next to the heatmap); the
volume difference and landmark metrics come in later milestones.
Only valid vertices are used; invalid ones (no counterpart on the reference) are
reported as a fraction so the reader knows how much of the surface was compared.
"""

import numpy as np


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
