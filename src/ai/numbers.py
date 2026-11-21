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
