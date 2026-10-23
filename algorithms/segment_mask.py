"""Segment Mask: a mask made from segments (labels from Segments or Voronoi).

- "random": each segment gets a random value in 0..1.
- "pick": each segment is 1 with probability Fraction, otherwise 0. Mask Merge with
  this mask takes some segments from one image and the rest from another.
- "borders": lines Width pixels wide along the boundaries between segments.
- "size": the segment's rank by area, 0 for the smallest to 1 for the largest.

Random values are drawn from Seed per segment id, so a seed always gives the same
mask, and the same at proxy and full resolution (segments made at ANALYSIS_SIZE keep
their ids). Pixels with label 0 (no segment) get 0, except in "borders", where 0 is
a segment like any other. Feather blurs the result; Width and Feather are spatial.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from imgfx.filters import label_geometry

NAME = "Segment Mask"
CATEGORY = "Segments"
DESCRIPTION = "A mask from segments: random values, a random pick, their borders, or their size."
INPUTS = {"labels": "labels"}
OUTPUT = "scalar"
PARAMS = {
    "mode":     {"type": "enum", "default": "pick", "options": ["random", "pick", "borders", "size"]},
    "fraction": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
    "width":    {"type": "float", "default": 2.0, "min": 0.5, "max": 200.0, "step": 0.5, "spatial": True,
                 "label": "Width (px)"},
    "feather":  {"type": "float", "default": 0.0, "min": 0.0, "max": 200.0, "step": 0.5, "spatial": True,
                 "label": "Feather (px)"},
    "invert":   {"type": "bool", "default": False},
    "seed":     {"type": "seed", "default": 1},
}


def _borders(labels, width):
    """Pixels on both sides of a boundary are half a pixel from it; others are that
    plus their distance from those pixels."""
    across = labels[:, :-1] != labels[:, 1:]
    down = labels[:-1] != labels[1:]
    edge = np.zeros(labels.shape, bool)
    edge[:, :-1] |= across
    edge[:, 1:] |= across
    edge[:-1] |= down
    edge[1:] |= down
    if not edge.any():
        return np.zeros(labels.shape, np.float32)
    d = distance_transform_edt(~edge) + 0.5
    # Width at least about a pixel, so thin lines don't vanish at proxy scale (as in Skeleton).
    return np.clip(max(width, 1.0) / 2 + 0.5 - d, 0, 1).astype(np.float32)


def run(labels, mode, fraction, width, feather, invert, seed, ctx):
    n = int(labels.max()) + 1
    if mode == "borders":
        m = _borders(labels, width)
    else:
        if mode == "size":
            area = label_geometry(labels)[0]
            present = np.flatnonzero(area[1:] > 0) + 1
            per_id = np.zeros(n, np.float32)
            if len(present) > 1:
                order = present[np.argsort(area[present], kind="stable")]
                per_id[order] = np.linspace(0, 1, len(order), dtype=np.float32)
            elif len(present) == 1:
                per_id[present] = 1
        else:
            draw = np.random.default_rng(seed).random(n).astype(np.float32)
            per_id = draw if mode == "random" else (draw < fraction).astype(np.float32)
        per_id[0] = 0
        m = per_id[labels]
    if feather > 0.3:
        m = gaussian_filter(m, feather)
    if invert:
        m = 1 - m
    return np.asarray(m, np.float32)
