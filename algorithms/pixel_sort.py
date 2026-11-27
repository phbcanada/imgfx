"""Pixel Sort: sort the pixels of each stretch of a mask along lines at an angle.

The image is cut into parallel lines running at Angle (0° = to the right, 90° = up).
Along each line, every stretch where the mask is at least Threshold is a run, and
the pixels in a run are reordered by Key, rising in the line's direction (or falling,
with Order "descending"). Pixels outside the mask stay where they are. Interval ideas
from satyarth/pixelsort map onto the mask: Range Mask sorts by brightness ranges,
inverted Edges sorts between edges, Segment Mask "borders" sorts within segments.

Max length (spatial) cuts long runs into pieces of at most that length, each run's
cuts shifted by a random amount (Seed), so the sorted streaks don't line up; 0 leaves
runs whole. Runs shorter than Min length (spatial) are left unsorted.

Pixels are moved whole, never resampled: the result has exactly the input's pixels,
and an rgba pixel keeps its alpha. Keys are measured on unpremultiplied colour, in
OKLab (lightness, chroma, hue), or as a straight channel. Lines are one pixel apart at
any scale and run lengths are in pixels, so a sorted run covers the same part of the
image at every scale; the random cuts differ between proxy and full render.
"""

import numpy as np

from imgfx.sorting import KEYS, sort_runs

NAME = "Pixel Sort"
CATEGORY = "Distort"
DESCRIPTION = "Sort the pixels within a mask along lines at an angle (glitch streaks)."
INPUTS = {"image": "image", "mask": "scalar"}
OUTPUT = "same"
PARAMS = {
    "angle":      {"type": "float", "default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0, "label": "Angle (°)"},
    "key":        {"type": "enum", "default": "lightness", "options": KEYS},
    "order":      {"type": "enum", "default": "ascending", "options": ["ascending", "descending"]},
    "threshold":  {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
    "max_length": {"type": "float", "default": 0.0, "min": 0.0, "max": 10000.0, "step": 1.0, "spatial": True,
                   "label": "Max length (px)"},
    "min_length": {"type": "float", "default": 0.0, "min": 0.0, "max": 10000.0, "step": 1.0, "spatial": True,
                   "label": "Min length (px)"},
    "seed":       {"type": "seed", "default": 1},
}


def _lines(h, w, angle):
    """(order, line, t): pixel indices (row-major) ordered line by line and along
    each line; each pixel's line number and position along its line, in that order."""
    a = angle % 360
    if a % 90 == 0:  # exact: rotate the index grid so the lines become rows
        idx = np.rot90(np.arange(h * w).reshape(h, w), k=-int(a // 90))
        rows, cols = idx.shape
        return (idx.ravel(), np.repeat(np.arange(rows), cols), np.tile(np.arange(cols, dtype=np.float32), rows))
    theta = np.radians(angle)
    ux, uy = np.float32(np.cos(theta)), np.float32(-np.sin(theta))  # y points down
    ys, xs = np.divmod(np.arange(h * w), w)
    xs, ys = xs.astype(np.float32), ys.astype(np.float32)
    t = xs * ux + ys * uy
    line = np.round(ys * ux - xs * uy).astype(np.int64)
    order = np.lexsort((t, line))
    return order, line[order], t[order]


def run(image, mask, angle, key, order, threshold, max_length, min_length, seed, ctx):
    h, w = mask.shape
    seq, line, t = _lines(h, w, angle)
    return sort_runs(image, mask, seq, line, t, key, order, threshold, max_length, min_length, seed)
