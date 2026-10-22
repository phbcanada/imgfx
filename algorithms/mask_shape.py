"""Mask Shape: threshold a scalar softly, grow or shrink it, feather it.

1. Threshold: 0 below Low, 1 above High, a smooth ramp in between (a hard step at
   Low when High is not above it).
2. Grow (spatial, pixels): the edge (where the thresholded mask crosses 0.5) moves
   outwards by Grow, or inwards for negative values. This goes through a signed
   distance field, so it is equally fast for any amount, and it gives the grown mask
   a crisp, anti-aliased edge (the threshold's soft ramp is not kept).
3. Feather (spatial, pixels): Gaussian blur of that sigma.
4. Invert.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

NAME = "Mask Shape"
CATEGORY = "Mask"
DESCRIPTION = "Soft threshold, grow or shrink, feather and invert a mask."
INPUTS = {"mask": "scalar"}
OUTPUT = "scalar"
PARAMS = {
    "low":     {"type": "float", "default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01},
    "high":    {"type": "float", "default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01},
    "grow":    {"type": "float", "default": 0.0, "min": -500.0, "max": 500.0, "step": 0.5, "spatial": True,
                "label": "Grow / shrink (px)"},
    "feather": {"type": "float", "default": 0.0, "min": 0.0, "max": 500.0, "step": 0.5, "spatial": True,
                "label": "Feather (px)"},
    "invert":  {"type": "bool", "default": False},
}


def run(mask, low, high, grow, feather, invert, ctx):
    if high > low:
        t = np.clip((mask - np.float32(low)) / np.float32(high - low), 0, 1)
        m = t * t * (3 - 2 * t)
    else:
        m = (mask >= low).astype(np.float32)

    if abs(grow) >= 0.05:
        on = m >= 0.5
        if on.all() or not on.any():
            m = on.astype(np.float32)
        else:
            # Signed distance from the edge, in pixels: positive outside the mask.
            sd = distance_transform_edt(~on) - distance_transform_edt(on) + 0.5 * np.where(on, 1, -1)
            m = np.clip(np.float32(grow) - sd.astype(np.float32) + 0.5, 0, 1)

    if feather > 0.3:
        m = gaussian_filter(m, feather)
    if invert:
        m = 1 - m
    return np.asarray(m, np.float32)
