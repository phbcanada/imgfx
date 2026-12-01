"""Segment Height: a smooth dome over each segment, as a height field.

Each segment gets a dome peaking at 1 at its centroid. Its outline is the segment's
outline with the corners rounded off (the broad shape of the distance from the
centroid to the border, in every direction), grown just enough to take in the whole
segment, then scaled by Overlap: with Overlap above 1 neighbouring domes overlap. Where they do, the height is their
weighted average, each dome weighted by the cube of its own coordinate (1 at its
centre, 0 at its rim): a dome fades in smoothly where it starts, so the surface has
no steps or creases, and the valleys between segments are smooth saddles. Larger
Overlap makes wider, shallower valleys; valleys never quite reach 0 (only slopes
matter for Refract). Invert gives ridges along the borders and hollows at the
centres.

Every segment peaks at 1 whatever its size. The shape follows segments that can be
seen whole from their centroid (Voronoi cells, most compact segments); for a C-shaped
segment the dome is cut short where the border first crosses each direction. Label 0
(no segment) gets no dome. The canvas edge counts as a border.

Resolution: the domes are measured relative to each segment's own size, so proxy and
full render match.
"""

import numpy as np
from scipy.ndimage import find_objects

from imgfx import filters

NAME = "Segment Height"
CATEGORY = "Segments"
DESCRIPTION = "A smooth dome over each segment, blending into its neighbours (a height field for Refract)."
INPUTS = {"labels": "labels"}
OUTPUT = "scalar"
PARAMS = {
    "overlap": {"type": "float", "default": 1.3, "min": 1.0, "max": 2.0, "step": 0.01},
    "invert":  {"type": "bool", "default": False},
}

_ANGLES = 64    # directions in which each segment's border distance is measured
_STEP = 0.5     # ray-marching step, in pixels
_HARMONICS = 3  # how much of the outline's shape each dome follows (see _border_distances)


def _border_distances(labels, i, cx, cy, extent):
    """The distance from (cx, cy) to segment i's border, measured in _ANGLES directions
    and returned as its lowest Fourier coefficients (see _outline)."""
    h, w = labels.shape
    theta = np.arange(_ANGLES) * (2 * np.pi / _ANGLES)
    t = np.arange(_STEP, extent + _STEP, _STEP)
    xs = np.rint(cx + np.cos(theta)[:, None] * t).astype(np.intp)
    ys = np.rint(cy + np.sin(theta)[:, None] * t).astype(np.intp)
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    inside[inside] = labels[ys[inside], xs[inside]] == i
    outside = ~inside
    first = np.where(outside.any(axis=1), outside.argmax(axis=1), t.size)  # first sample outside
    r = np.maximum(t[np.minimum(first, t.size - 1)] - _STEP / 2, 1.0)
    r[first == t.size] = t[-1]
    # Keep only the outline's broad shape (its lowest harmonics around the circle):
    # a polygon's corners would crease the dome along every direction to a corner,
    # and the pixel staircase of the border would streak it. Evaluating the series
    # at each pixel's own angle (rather than interpolating samples) keeps it smooth.
    return np.fft.rfft(r)[:_HARMONICS + 1] / _ANGLES


def _outline(coeffs, theta):
    """The smoothed border distance at angles `theta`, from its Fourier coefficients."""
    r = np.full(theta.shape, coeffs[0].real, np.float32)
    for k in range(1, coeffs.size):
        r += np.float32(2 * coeffs[k].real) * np.cos(k * theta) - np.float32(2 * coeffs[k].imag) * np.sin(k * theta)
    return np.maximum(r, 1.0)


def run(labels, overlap, invert, ctx):
    h, w = labels.shape
    area, cxs, cys = filters.label_geometry(labels)
    num = np.zeros((h, w), np.float32)
    den = np.zeros((h, w), np.float32)
    for i, box in enumerate(find_objects(labels), start=1):
        if box is None or area[i] == 0:
            continue
        cx, cy = cxs[i], cys[i]
        extent = np.hypot(box[0].stop - box[0].start, box[1].stop - box[1].start) + 2
        coeffs = _border_distances(labels, i, cx, cy, extent)
        # The smoothed outline cuts corners: grow it until it takes in the whole segment,
        # so every pixel has at least its own dome, then add the overlap.
        own = labels[box] == i
        oy, ox = np.nonzero(own)
        ox = ox + np.float32(box[1].start) - np.float32(cx)
        oy = oy + np.float32(box[0].start) - np.float32(cy)
        cover = float((np.hypot(ox, oy) / _outline(coeffs, np.arctan2(oy, ox))).max())
        coeffs = coeffs * (overlap * max(cover, 1.0))
        far = float(_outline(coeffs, np.linspace(0, 2 * np.pi, _ANGLES, endpoint=False)).max())
        x0, x1 = max(int(cx - far), 0), min(int(np.ceil(cx + far)) + 1, w)
        y0, y1 = max(int(cy - far), 0), min(int(np.ceil(cy + far)) + 1, h)
        dx = np.arange(x0, x1, dtype=np.float32)[None, :] - np.float32(cx)
        dy = np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(cy)
        rim = _outline(coeffs, np.arctan2(dy, dx))
        s = 1 - np.hypot(dx, dy) / rim  # 1 at the centroid, 0 at the dome's rim
        s = np.maximum(s, 0).astype(np.float32)
        weight = s * s * s  # fades in with zero slope and curvature: no seam at a dome's rim
        num[y0:y1, x0:x1] += weight * (1 - (1 - s) ** 2)  # the dome: flat on top, sloping at the rim
        den[y0:y1, x0:x1] += weight
    out = np.divide(num, den, out=np.zeros_like(num), where=den > 1e-12)
    return 1 - out if invert else out
