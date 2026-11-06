"""Gradient Field: offsets that follow the slope of a scalar field.

Each offset points uphill ("uphill"), downhill ("downhill") or along the contour lines
("along", uphill turned 90° counter-clockwise on screen). Its length is Amount times
the local steepness relative to the field's steep parts (the 99th percentile of the
slope), capped at 1: steepness is a ratio, so the field looks the same at proxy and
full resolution. Amount is the longest offset, as a percentage of the canvas's long
side (1 % is 40 px on a 4000 px image), so it means the same on any image size.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

NAME = "Gradient Field"
CATEGORY = "Field"
DESCRIPTION = "Offsets along the slope of a scalar field (or along its contours)."
INPUTS = {"field": "scalar"}
OUTPUT = "vector"
PARAMS = {
    "amount":    {"type": "float", "default": 1.0, "min": 0.0, "max": 25.0, "step": 0.05,
                  "label": "Amount (% of long side)"},
    "direction": {"type": "enum", "default": "uphill", "options": ["uphill", "downhill", "along"]},
    "smooth":    {"type": "float", "default": 2.0, "min": 0.0, "max": 200.0, "step": 0.5, "spatial": True,
                  "label": "Smooth (px)"},
}


def run(field, amount, direction, smooth, ctx):
    f = gaussian_filter(field, smooth) if smooth > 0.3 else np.asarray(field, np.float32)
    gy, gx = np.gradient(f)
    length = np.hypot(gx, gy)
    top = float(np.percentile(length, 99))
    out = np.zeros((*field.shape, 2), np.float32)
    if top <= 0:
        return out
    # Unit direction times relative steepness, capped at 1.
    longest = np.float32(amount / 100 * max(ctx.width, ctx.height))
    k = np.minimum(length / top, 1) / np.maximum(length, 1e-12) * longest
    if direction == "downhill":
        k = -k
    if direction == "along":
        out[..., 0], out[..., 1] = gy * k, -gx * k  # y points down: this turns counter-clockwise on screen
    else:
        out[..., 0], out[..., 1] = gx * k, gy * k
    return out
