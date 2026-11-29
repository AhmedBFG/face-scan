"""How many decimals to print for the changes and the noise floor of one comparison.

Found by running a scan session with the language model on: a change of 2.54 mm and a noise floor of 2.47 mm
both print as "2.5 mm", so the fallback sentence read "2.5 mm, above the noise floor of 2.5 mm" (a
contradiction to a reader), and the model itself called the 2.5 mm change "within the noise floor".
Pure Python, no imports: the window and the report both use it.
"""


def change_decimals(change):
    """1, or 2 when the largest outward or inward change and the noise floor would otherwise print as the same
    number although they differ. `change` is the report's change dict (None or without a floor: 1)."""
    if not change or change.get("noise_floor_mm") is None:
        return 1
    floor = change["noise_floor_mm"]
    for label in ("outward", "inward"):
        mm = change[label]["mm"]
        if mm != floor and f"{mm:.1f}" == f"{floor:.1f}":
            return 2
    return 1


def volume_line(regions):
    """The regions that changed by more than the noise floor, largest volume first, as one sentence; '' when there
    are no region rows or no floor (then there are no volumes, see surface_stats.region_change)."""
    rows = [r for r in regions or [] if r["outward_ml"] is not None]
    if not rows:
        return ""
    changed = sorted((r for r in rows if r["outward_ml"] or r["inward_ml"]), key=lambda r: -(r["outward_ml"] + r["inward_ml"]))
    if not changed:
        return "No region changed by more than the noise floor."
    parts = [r["region"] + " " + " and ".join(f"{r[k + '_ml']:.2f} ml {word}" for k, word in (("outward", "out"), ("inward", "in"))
                                              if r[k + "_ml"]) for r in changed]
    return "Volume above the noise floor: " + "; ".join(parts) + "."
