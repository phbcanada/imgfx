"""Contours: iso-lines, bands or terraces of any scalar field.

The levels are (k + Offset) / Count for whole numbers k; the default Offset of 0.5
keeps them off 0 and 1, so the flat background of a mask gets no line.

- "lines": 1 on each level line, Width pixels wide, fading out over Softness. The
  distance to the nearest level in pixels is estimated as (distance in value) /
  (slope), so line widths are true pixel widths wherever the field has a slope, and
  stay the same at proxy and full resolution (Width and Softness are spatial).
- "bands": alternate 0 and 1 between levels, with edges Softness pixels soft.
- "steps": the field posterised to Count terraces (0..1).

Smooth blurs the field a little first, so noisy fields give clean lines.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

NAME = "Contours"
CATEGORY = "Mask"
DESCRIPTION = "Level lines, alternating bands or terraces of a scalar field."
INPUTS = {"field": "scalar"}
OUTPUT = "scalar"
PARAMS = {
    "mode":     {"type": "enum", "default": "lines", "options": ["lines", "bands", "steps"]},
    "count":    {"type": "int", "default": 10, "min": 1, "max": 200},
    "offset":   {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
    "width":    {"type": "float", "default": 2.0, "min": 0.1, "max": 200.0, "step": 0.1, "spatial": True,
                 "label": "Width (px)"},
    "softness": {"type": "float", "default": 1.0, "min": 0.0, "max": 200.0, "step": 0.1, "spatial": True,
                 "label": "Softness (px)"},
    "smooth":   {"type": "float", "default": 1.0, "min": 0.0, "max": 100.0, "step": 0.5, "spatial": True,
                 "label": "Smooth (px)"},
}


def run(field, mode, count, offset, width, softness, smooth, ctx):
    f = gaussian_filter(field, smooth) if smooth > 0.3 else np.asarray(field, np.float32)
    v = f * np.float32(count) - np.float32(offset)  # levels at whole numbers of v

    if mode == "steps":
        k = np.floor(v + 1)  # terraces between levels; k = 0 below the first level
        return np.clip(k / np.float32(count), 0, 1).astype(np.float32)

    gy, gx = np.gradient(v)
    slope = np.maximum(np.hypot(gx, gy), 1e-6)       # levels per pixel
    level_dist = np.abs(v - np.round(v))             # 0..0.5, in levels
    d = level_dist / slope                           # pixels to the nearest level
    soft = max(softness, 0.5)                        # at least anti-aliased

    if mode == "lines":
        out = np.clip((width / 2 + soft / 2 - d) / soft, 0, 1)
    else:  # bands: the parity of the band, fading to 0.5 at each level
        band = (np.floor(v) % 2).astype(np.float32)
        out = 0.5 + (band - 0.5) * np.clip(d / (soft / 2), 0, 1)
    return np.asarray(out, np.float32)
