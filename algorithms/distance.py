"""Distance: how far each pixel is from a mask, as 0..1 over Range.

Pixels where the mask is at least Threshold count as "on". "outside" measures the
distance from the nearest on pixel (0 on the mask, rising away from it); "inside"
measures the distance from the nearest off pixel (0 outside the mask, rising towards
its middle). Distances are divided by Range (a spatial parameter) and clipped to 1,
so the field looks the same at proxy and full resolution.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

NAME = "Distance"
CATEGORY = "Field"
DESCRIPTION = "Distance from a mask, 0 at the mask rising to 1 at Range."
INPUTS = {"mask": "scalar"}
OUTPUT = "scalar"
PARAMS = {
    "threshold": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
    "range":     {"type": "float", "default": 100.0, "min": 1.0, "max": 5000.0, "step": 1.0, "spatial": True,
                  "label": "Range (px)"},
    "measure":   {"type": "enum", "default": "outside", "options": ["outside", "inside"]},
}


def run(mask, threshold, range, measure, ctx):
    on = mask >= threshold
    if measure == "inside":
        on = ~on
    if not on.any():
        return np.ones(mask.shape, np.float32)
    d = distance_transform_edt(~on)
    return np.clip(d / max(range, 1e-3), 0, 1).astype(np.float32)
