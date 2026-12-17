"""Voronoi: cells around points placed by a scalar field, as labels.

Each pixel gets the id of its nearest point. The points are either
- "peaks": local maxima of the field (after a Smooth blur) that are at least Spacing
  pixels apart and at least Threshold high, so cells grow around bright features; or
- "scatter": random points about Spacing pixels apart, kept with probability equal to
  the field's value there, so cells are small where the field is bright and large
  where it is dark. The points are drawn from Seed in canvas coordinates, so proxy and
  full render place the same points.
Spacing and Smooth are spatial. Ids start at 1; with no points everything is 0.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.feature import peak_local_max

NAME = "Voronoi"
CATEGORY = "Generate"
DESCRIPTION = "Cells around the peaks of a field, or scattered by its brightness (labels)."
INPUTS = {"field": "scalar"}
OUTPUT = "labels"
PARAMS = {
    "mode":      {"type": "enum", "default": "scatter", "options": ["scatter", "peaks"]},
    "spacing":   {"type": "float", "default": 60.0, "min": 2.0, "max": 2000.0, "step": 1.0, "spatial": True,
                  "label": "Spacing (px)"},
    "threshold": {"type": "float", "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01},
    "smooth":    {"type": "float", "default": 4.0, "min": 0.0, "max": 200.0, "step": 0.5, "spatial": True,
                  "label": "Smooth (px)"},
    "seed":      {"type": "seed", "default": 1},
}

_MAX_POINTS = 2_000_000


def _scatter(field, spacing, seed, ctx):
    h, w = field.shape
    full_w, full_h = w / ctx.scale, h / ctx.scale
    n = int(min(_MAX_POINTS, round(full_w * full_h / (spacing / ctx.scale) ** 2)))
    rng = np.random.default_rng(seed)
    u = rng.random((n, 2))
    keep_draw = rng.random(n)
    rows = np.minimum((u[:, 1] * h).astype(np.intp), h - 1)
    cols = np.minimum((u[:, 0] * w).astype(np.intp), w - 1)
    keep = keep_draw < np.clip(field[rows, cols], 0, 1)
    return rows[keep], cols[keep]


def run(field, mode, spacing, threshold, smooth, seed, ctx):
    if mode == "peaks":
        f = gaussian_filter(field, smooth) if smooth > 0.3 else field
        peaks = peak_local_max(f, min_distance=max(1, round(spacing)), threshold_abs=threshold, exclude_border=False)
        rows, cols = peaks[:, 0], peaks[:, 1]
    else:
        rows, cols = _scatter(field, spacing, seed, ctx)
    if len(rows) == 0:
        return np.zeros(field.shape, np.int32)
    ids = np.zeros(field.shape, np.int32)
    ids[rows, cols] = np.arange(1, len(rows) + 1, dtype=np.int32)  # a later point on the same pixel wins
    _, (iy, ix) = distance_transform_edt(ids == 0, return_indices=True)
    return ids[iy, ix]
