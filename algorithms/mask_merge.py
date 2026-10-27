"""Mask Merge: lay a second image over the first where a mask says so.

Both images are fitted to the canvas (Align), then the other is composited over the base with
Porter-Duff "over" on premultiplied colour, its coverage multiplied by the mask and
Opacity: out = base * (1 - m * other_alpha) + other * m. With an opaque other image
this is a plain blend by the mask. Softness blurs the mask first (a spatial
parameter); Invert swaps where the other image shows.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from imgfx.align import MODES, place

NAME = "Mask Merge"
CATEGORY = "Merge"
ALIGNS = True  # inputs arrive at their own size; Align fits them
DESCRIPTION = "Show a second image over the first through a mask."
INPUTS = {"base": "image", "other": "image", "mask": "scalar"}
OUTPUT = "same"
PARAMS = {
    "opacity":  {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
    "softness": {"type": "float", "default": 0.0, "min": 0.0, "max": 200.0, "step": 0.5, "spatial": True,
                 "label": "Softness (px)"},
    "invert":   {"type": "bool", "default": False},
    "align":    {"type": "enum", "default": "fill", "options": list(MODES)},
}


def run(base, other, mask, opacity, softness, invert, align, ctx):
    if base.shape[:2] != (ctx.height, ctx.width):
        base = place(base, ctx.width, ctx.height, align)
    other = place(other, ctx.width, ctx.height, align)
    m = np.clip(mask, 0, 1)
    if softness > 0.3:
        m = gaussian_filter(m, softness)
    if invert:
        m = 1 - m
    m = (m * np.float32(opacity))[..., None]
    other_alpha = other[..., 3:4] if other.shape[2] == 4 else np.float32(1)
    keep = 1 - m * other_alpha
    out = np.empty(base.shape, np.float32)
    out[..., :3] = base[..., :3] * keep + other[..., :3] * m
    if base.shape[2] == 4:
        out[..., 3:4] = base[..., 3:4] * keep + m * other_alpha
    return out
