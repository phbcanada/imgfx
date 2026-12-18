"""Tangent Flow: a direction at every pixel, following edges where there are any.

Edge Flow is zero in flat areas, which is right for smearing along edges but leaves
hatching and pencil shading nothing to follow on a sky or a cheek. Tangent Flow gives
every pixel a direction of the same length (Amount, a percentage of the canvas's long
side), so Smear, Flow Sort and Sketch Lines treat every area alike.

The input is an image (the edges of its OKLab lightness) or a scalar (its own contours,
so Depth gives strokes that wrap round the form). The directions start as Edge Flow's:
the structure tensor's, after a Blur and averaged over Smooth, each with a confidence
w = coherence × edge strength (Strength and Threshold as in Edge Flow). They then
spread into flat areas, as the edge tangent flow of Kang, Lee and Chui (*Coherent Line
Drawing*, 2007) does, though here in one step rather than by repeated smoothing: a
Gaussian average of Reach / 2, weighted by w, gives the directions of the edges round
about, and it takes over from the pixel's own direction as w falls. It is trusted less
with distance from the nearest confident edge (w at least 0.25), falling off as
exp(−(d / Reach)²), and gives way to Base angle beyond. Follow edges blends the result
with Base angle everywhere: 0 gives Base angle alone, 1 lets edges decide wherever
they reach.

Directions are axes, so they are averaged as angles doubled (two edges pointing
opposite ways agree instead of cancelling). Base angle is the direction of the result
(counter-clockwise from the right, as every angle in imgfx), whichever Direction is
chosen; "across" turns only the directions taken from edges. As in Edge Flow, each
vector gets the sign that makes it point right (or down where it is vertical), which
Smear, Flow Sort and Sketch Lines ignore. For an rgba image transparent pixels lend no
direction; the field itself covers the whole canvas.
"""

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from imgfx.color import rgb_to_oklab
from imgfx.filters import (edge_normaliser, orientation, structure_tensor, threshold_edges, unpremultiply,
                           weighted_gaussian)

NAME = "Tangent Flow"
CATEGORY = "Field"
DESCRIPTION = "Directions everywhere: along the image's edges near them, spreading into flat areas, else a base angle."
INPUTS = {"image": ["image", "scalar"]}
OUTPUT = "vector"
PARAMS = {
    "direction":  {"type": "enum", "default": "along", "options": ["along", "across"]},
    "amount":     {"type": "float", "default": 0.5, "min": 0.0, "max": 25.0, "step": 0.05,
                   "label": "Amount (% of long side)"},
    "blur":       {"type": "float", "default": 4.0, "min": 2.0, "max": 50.0, "step": 0.5, "spatial": True,
                   "label": "Blur (px)"},
    "smooth":     {"type": "float", "default": 16.0, "min": 0.5, "max": 200.0, "step": 0.5, "spatial": True,
                   "label": "Smooth (px)"},
    "strength":   {"type": "float", "default": 4.0, "min": 0.1, "max": 50.0, "step": 0.1},
    "threshold":  {"type": "float", "default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01},
    "reach":      {"type": "float", "default": 200.0, "min": 0.0, "max": 4000.0, "step": 5.0, "spatial": True,
                   "label": "Reach (px)"},
    "follow":     {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01, "label": "Follow edges"},
    "base_angle": {"type": "angle", "default": 45.0, "step": 1.0, "label": "Base angle"},
}

_CONFIDENT = 0.25  # edges at least this confident count for the distance that limits Reach
_GRID_SIGMA = 4.0  # the wide average runs on a grid where its sigma is about this many cells


def run(image, direction, amount, blur, smooth, strength, threshold, reach, follow, base_angle, ctx):
    if image.ndim == 2:
        plane, alpha = np.asarray(image, np.float32), None
    else:
        rgb, alpha = unpremultiply(image)
        plane = rgb_to_oklab(np.maximum(rgb, 0))[..., 0]
    h, w = plane.shape
    jxx, jxy, jyy = structure_tensor(plane, blur, smooth, alpha)
    angle, coherence, energy = orientation(jxx, jxy, jyy)
    edge = np.clip(energy * np.float32(edge_normaliser(blur) * strength), 0, 1).astype(np.float32)
    conf = coherence * threshold_edges(edge, threshold)
    if alpha is not None:
        conf *= alpha
    # Doubled angles of the stroke direction, in screen coordinates (y down). The
    # tensor's angle is the gradient's; "along" is a quarter turn from it, which
    # doubled is a half turn: the negated vector.
    sign = np.float32(-1.0 if direction == "along" else 1.0)
    u = np.stack([np.cos(2 * angle) * sign, np.sin(2 * angle) * sign], -1).astype(np.float32)
    b = -np.radians(base_angle) * 2  # counter-clockwise on screen is a negative screen angle
    base = np.array([np.cos(b), np.sin(b)], np.float32)

    if reach > 0 and (conf >= _CONFIDENT).any():
        far = _wide_average(u, conf, reach / 2)
        d = distance_transform_edt(conf < _CONFIDENT).astype(np.float32)
        near = np.exp(-(d / np.float32(reach)) ** 2)
    else:
        far, near = np.zeros_like(u), np.zeros((h, w), np.float32)
    edges = conf[..., None] * u + ((1 - conf) * near)[..., None] * far
    trust = conf + (1 - conf) * near
    v = np.float32(follow) * edges + (1 - np.float32(follow) * trust)[..., None] * base
    phi = 0.5 * np.arctan2(v[..., 1], v[..., 0])
    dx, dy = np.cos(phi), np.sin(phi)
    flip = (dx < -1e-6) | ((np.abs(dx) <= 1e-6) & (dy < 0))
    length = np.float32(amount / 100 * max(ctx.width, ctx.height))
    k = np.where(flip, -length, length).astype(np.float32)
    out = np.empty((h, w, 2), np.float32)
    out[..., 0] = dx * k
    out[..., 1] = dy * k
    return out


def _wide_average(u, weight, sigma):
    """Gaussian average of u (H×W×2) weighted by `weight`, on a coarser grid when sigma
    is large; 0 where no weight is in reach."""
    h, w = weight.shape
    f = max(1.0, sigma / _GRID_SIGMA)
    if f < 1.5:
        return weighted_gaussian(u, weight, sigma)
    size = (max(1, round(w / f)), max(1, round(h / f)))
    ws = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)
    us = cv2.resize(u * weight[..., None], size, interpolation=cv2.INTER_AREA)
    us = np.divide(us, ws[..., None], out=np.zeros_like(us), where=ws[..., None] > 1e-6)
    out = weighted_gaussian(us, ws, sigma / f)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
