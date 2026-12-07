"""Thin Edges: thin lines along the crests of a scalar, such as the soft ridges of Edges.

A soft edge in the image gives Edges a band several pixels wide; this finds the line
along the top of each band, as Canny's non-maximum suppression does, and works on any
scalar (Depth, Distance, a mask...).

1. The field is smoothed by Smooth (a Gaussian; at least 2 px at 4000 px, since a
   default proxy can't show finer structure). Valleys looks for the crests of
   1 − field instead, so the troughs of Distance or the dark lines of a mask are found.
2. The direction across a crest is the direction in which the smoothed field curves
   down most: the eigenvector of its Hessian (second derivatives) with the lower
   eigenvalue.
3. Non-maximum suppression: a pixel is on a crest when it is at least as high as the
   field one pixel either side along that direction and the field curves down there.
   A parabola through the three values places the crest to a fraction of a pixel.
4. Hysteresis: crest pixels at least Thresholds' high value are kept, with weaker ones
   down to its low value that connect to them (8-connected). Pieces shorter than
   Min length are then dropped (their pixel count stands for their length).
5. The kept crests are drawn Width wide with an anti-aliased edge: each pixel's
   distance to the line through its nearest crest pixel's exact crest position. Crest
   positions are sub-pixel and Width is spatial, so proxies match full renders, apart
   from crests near the low threshold, which may come and go.

With Strength (on by default), a line's brightness is the field's value on its crest (1 − field for
Valleys) instead of 1.

Softness shapes a line across its width: at 0 it is solid with a one-pixel
anti-aliased edge; higher values move the start of the fade towards the centre, so
at 1 the opacity rolls off smoothly (a smoothstep) all the way from the centre line
to the edge, and a soft line looks about half as heavy as a solid one.
"""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

NAME = "Thin Edges"
CATEGORY = "Mask"
DESCRIPTION = "Thin lines along the crests (or troughs) of a scalar, such as Edges."
INPUTS = {"field": "scalar"}
OUTPUT = "scalar"
PARAMS = {
    "find":       {"type": "enum", "default": "ridges", "options": ["ridges", "valleys"]},
    "smooth":     {"type": "float", "default": 2.0, "min": 2.0, "max": 50.0, "step": 0.5, "spatial": True,
                   "label": "Smooth (px)"},
    "thresholds": {"type": "range", "default": [0.05, 0.2], "min": 0.0, "max": 1.0, "step": 0.01},
    "min_length": {"type": "float", "default": 0.0, "min": 0.0, "max": 1000.0, "step": 1.0, "spatial": True,
                   "label": "Min length (px)"},
    "width":      {"type": "float", "default": 2.0, "min": 0.5, "max": 100.0, "step": 0.5, "spatial": True,
                   "label": "Width (px)"},
    "softness":   {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05},
    "strength":   {"type": "bool", "default": True},
}

MIN_SIGMA = 0.5   # pixels at the current scale; below this the smoothing does nothing
MIN_CURVE = 1e-6  # the field must curve down at least this much: flat plateaus have no crest


def run(field, find, smooth, thresholds, min_length, width, softness, strength, ctx):
    f = np.asarray(field, np.float32)
    if find == "valleys":
        f = 1 - f
    sigma = max(smooth, MIN_SIGMA)
    s = gaussian_filter(f, sigma)
    fxx = gaussian_filter(f, sigma, order=(0, 2))
    fyy = gaussian_filter(f, sigma, order=(2, 0))
    fxy = gaussian_filter(f, sigma, order=(1, 1))

    # Direction of the Hessian's lower eigenvalue (strongest downward curvature).
    theta = 0.5 * np.arctan2(2 * fxy, fxx - fyy) + np.pi / 2
    nx, ny = np.cos(theta).astype(np.float32), np.sin(theta).astype(np.float32)

    h, w = f.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    plus = map_coordinates(s, [yy + ny, xx + nx], order=1, mode="nearest")
    minus = map_coordinates(s, [yy - ny, xx - nx], order=1, mode="nearest")
    curve = plus - 2 * s + minus
    crest = (s >= plus) & (s >= minus) & (curve < -MIN_CURVE)

    low, high = thresholds
    weak = crest & (s >= low)
    if not weak.any():
        return np.zeros(f.shape, np.float32)
    n, labels = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[np.unique(labels[weak & (s >= high)])] = True
    keep[0] = False
    if min_length > 0:
        keep &= np.bincount(labels.ravel(), minlength=n) >= min_length
    kept = keep[labels]
    if not kept.any():
        return np.zeros(f.shape, np.float32)

    # Sub-pixel crest offset along (nx, ny): the vertex of a parabola through the three values.
    offset = np.where(kept, (minus - plus) / (2 * np.minimum(curve, -MIN_CURVE)), 0).astype(np.float32)

    _, (iy, ix) = distance_transform_edt(~kept, return_indices=True)
    cx, cy = nx[iy, ix], ny[iy, ix]
    dx, dy = xx - ix, yy - iy
    across = np.abs(dx * cx + dy * cy - offset[iy, ix])
    along = np.maximum(np.abs(dx * cy - dy * cx) - 0.5, 0)  # beyond the crest pixel: line ends
    d = np.hypot(across, along)
    # Width at least about a pixel, so thin lines don't vanish at proxy scale (as Skeleton).
    # Opacity fades from `inner` to `outer`: the last pixel only (anti-aliasing) at
    # Softness 0, from the centre line at Softness 1.
    half = max(width, 1.0) / 2
    outer = half + 0.5
    inner = (half - 0.5) * (1 - softness)
    t = np.clip((outer - d) / (outer - inner), 0, 1)
    out = t * t * (3 - 2 * t)
    if strength:
        out *= np.clip(f[iy, ix], 0, 1)
    return out.astype(np.float32)
