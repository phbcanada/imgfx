"""Reaction-Diffusion: Gray-Scott patterns (spots, stripes, mazes, coral) grown from a mask.

Two chemicals U and V react and diffuse (Karl Sims's formulation: diffusion rates 1
and 0.5, 3×3 Laplacian, time step 1). U starts at 1 everywhere; V starts as small
random patches where the mask is above 0.5, from Seed (U = 0.5, V = 0.25 as in
Pearson's paper; V = 0.5 for worms, which die out from less). Feed and kill rates
come from the Pattern preset. With Confine on, V is held at 0 outside the mask, so the pattern
fills the mask only; otherwise it spreads from the mask over the whole canvas. The
result is V, scaled so its typical maximum is 1.

The simulation runs on its own grid, whose cell size is set by Size (the pattern's
period, in full-resolution pixels) and the full canvas size, never by the preview
scale, so a proxy and the full render run exactly the same simulation and differ
only in the final resize. The grid is capped at MAX_GRID cells on its long side
(Size is raised to fit, with a warning). Slow, so it runs on request (LIVE = False).
"""

import logging

import cv2
import numpy as np

from imgfx import fields

log = logging.getLogger(__name__)

NAME = "Reaction-Diffusion"
CATEGORY = "Generate"
DESCRIPTION = "Gray-Scott patterns grown from a mask: spots, stripes, mazes, coral."
INPUTS = {"mask": "scalar"}
OUTPUT = "scalar"
LIVE = False
PARAMS = {
    "pattern":    {"type": "enum", "default": "coral", "options": ["spots", "stripes", "maze", "coral", "holes", "worms"]},
    "size":       {"type": "float", "default": 40.0, "min": 2.0, "max": 2000.0, "step": 1.0, "label": "Size (px)"},
    "iterations": {"type": "int", "default": 4000, "min": 100, "max": 50000, "step": 100},
    "confine":    {"type": "bool", "default": False},
    "seed":       {"type": "seed", "default": 1},
}

# (feed, kill, starting V in the seed patches) for Karl Sims's formulation.
_PRESETS = {
    "spots":   (0.0367, 0.0649, 0.25),
    "stripes": (0.022, 0.051, 0.25),
    "maze":    (0.029, 0.057, 0.25),
    "coral":   (0.0545, 0.062, 0.25),
    "holes":   (0.039, 0.058, 0.25),
    "worms":   (0.078, 0.061, 0.5),
}
_DU, _DV = 1.0, 0.5
_LAPLACIAN = np.array([[0.05, 0.2, 0.05], [0.2, -1.0, 0.2], [0.05, 0.2, 0.05]], np.float32)
# Typical period of the patterns, in grid cells (measured on the presets: 15-18).
_PERIOD = 16.0
MAX_GRID = 1200


def run(mask, pattern, size, iterations, confine, seed, ctx):
    h, w = mask.shape
    full_w, full_h = w / ctx.scale, h / ctx.scale
    cell = size / _PERIOD  # full-resolution pixels per grid cell
    if max(full_w, full_h) / cell > MAX_GRID:
        cell = max(full_w, full_h) / MAX_GRID
        log.warning("Reaction-Diffusion: Size raised to %.0f px to keep the grid at %d cells", cell * _PERIOD, MAX_GRID)
    gw, gh = max(8, round(full_w / cell)), max(8, round(full_h / cell))

    m = fields.resize(np.ascontiguousarray(mask, np.float32), gw, gh)
    inside = (m >= 0.5).astype(np.float32)
    rng = np.random.default_rng(seed)
    # Seed V in sparse patches four grid cells wide.
    patches = cv2.resize((rng.random((max(1, gh // 4), max(1, gw // 4))) < 0.25).astype(np.float32), (gw, gh),
                         interpolation=cv2.INTER_NEAREST)
    seeded = patches * inside
    feed, kill, v0 = _PRESETS[pattern]
    v = np.float32(v0) * seeded
    u = 1.0 - 0.5 * seeded
    for _ in range(iterations):
        lu = cv2.filter2D(u, -1, _LAPLACIAN, borderType=cv2.BORDER_REFLECT)
        lv = cv2.filter2D(v, -1, _LAPLACIAN, borderType=cv2.BORDER_REFLECT)
        uvv = u * v * v
        u += _DU * lu - uvv + feed * (1 - u)
        v += _DV * lv + uvv - (kill + feed) * v
        if confine:
            v *= inside
    top = float(np.percentile(v, 99.5))
    out = np.clip(v / top, 0, 1) if top > 1e-6 else np.zeros_like(v)
    return fields.resize(out.astype(np.float32), w, h)
