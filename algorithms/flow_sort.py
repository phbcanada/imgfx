"""Flow Sort: Pixel Sort along the streamlines of a vector field instead of straight lines.

Streamlines are traced through the field from seed points about Spacing apart, both
forwards and backwards, re-reading the direction at every step, and kept about
Spacing apart: a line stops where it comes within about half of Spacing of an
earlier line (after Jobard and Lefer's evenly spaced streamlines), at the canvas
edge, where the field is zero, or when it closes on itself. Each pixel then belongs
to its nearest streamline point, which gives it a line and a position along it,
and the pixels are sorted as Pixel Sort sorts them: every stretch of a line where
the mask is at least Threshold is a run, reordered by Key, rising in the direction
the field points (falling with Order "descending"). A line is a band about Spacing
wide, so Spacing is the width of the sorted streaks.

Directions are followed as axes, as in Smear, so fields whose sign flips (Edge Flow)
give smooth lines; for those, which way along a line counts as "rising" follows the
field at the line's seed and can differ between neighbouring lines. Max length and
Min length cut and skip runs as in Pixel Sort.

Pixels are moved whole, never resampled, which makes the streaks' edges jagged:
each line is a band of whole pixels (a staircase where it curves) and each run
starts and stops on a pixel. Supersample sorts at 2 or 3 times the size (the image
enlarged without interpolation, so unsorted pixels come back exactly; the field and
mask interpolated, so band edges and run ends follow them below a pixel) and
shrinks the result by averaging, which anti-aliases both; it costs about 4 or 9
times the time and memory, so it is best left at 1 while exploring a large
image. Fade blends each run's sorted pixels into the original ones near its ends,
so streaks fade in and out. Resolution: Spacing and lengths are
spatial and the field scales with the image, so streaks cover the same parts of the
image at every scale, but the lines are placed anew at each scale: a proxy shows the
same kind of streaks as the full render, not the same streaks.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

from imgfx import fields, streamlines
from imgfx.sorting import KEYS, sort_runs

NAME = "Flow Sort"
CATEGORY = "Distort"
DESCRIPTION = "Sort the pixels within a mask along the streamlines of a vector field (curved glitch streaks)."
INPUTS = {"image": "image", "field": "vector", "mask": "scalar"}
OUTPUT = "same"
PARAMS = {
    "spacing":    {"type": "float", "default": 8.0, "min": 1.0, "max": 500.0, "step": 0.5, "spatial": True,
                   "label": "Spacing (px)"},
    "key":        {"type": "enum", "default": "lightness", "options": KEYS},
    "order":      {"type": "enum", "default": "ascending", "options": ["ascending", "descending"]},
    "threshold":  {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
    "max_length": {"type": "float", "default": 0.0, "min": 0.0, "max": 10000.0, "step": 1.0, "spatial": True,
                   "label": "Max length (px)"},
    "min_length": {"type": "float", "default": 0.0, "min": 0.0, "max": 10000.0, "step": 1.0, "spatial": True,
                   "label": "Min length (px)"},
    "fade":       {"type": "float", "default": 0.0, "min": 0.0, "max": 1000.0, "step": 1.0, "spatial": True,
                   "label": "Fade (px)"},
    "supersample": {"type": "int", "default": 1, "min": 1, "max": 3},
    "seed":       {"type": "seed", "default": 1},
}

def run(image, field, mask, spacing, key, order, threshold, max_length, min_length, fade, supersample, seed, ctx):
    if not (mask >= threshold).any():
        return np.array(image, np.float32)
    f = int(supersample)
    if f <= 1:
        return _sort(image, field, mask, spacing, key, order, threshold, max_length, min_length, fade, seed)
    h, w = mask.shape
    big = np.repeat(np.repeat(image, f, axis=0), f, axis=1)
    out = _sort(big, fields.resize(field, w * f, h * f), fields.resize(mask, w * f, h * f),
                spacing * f, key, order, threshold, max_length * f, min_length * f, fade * f, seed)
    del big
    return out.reshape(h, f, w, f, -1).mean(axis=(1, 3)).reshape(image.shape)


def _sort(image, field, mask, spacing, key, order, threshold, max_length, min_length, fade, seed):
    h, w = mask.shape
    ids, t, x, y = streamlines.trace(field, max(spacing, 1.0), seed)
    # Each pixel takes the line and position of the streamline point on it (the
    # earliest line's, where several land on one pixel), or else of the nearest one.
    pix = np.clip(np.round(y), 0, h - 1).astype(np.int64) * w + np.clip(np.round(x), 0, w - 1).astype(np.int64)
    first = np.argsort(-ids, kind="stable")  # later writes win: write the earliest lines last
    line = np.full(h * w, -1, np.int64)
    along = np.zeros(h * w, np.float32)
    line[pix[first]] = ids[first]
    along[pix[first]] = t[first]
    line, along = line.reshape(h, w), along.reshape(h, w)
    _, (iy, ix) = distance_transform_edt(line < 0, return_indices=True)
    line, along = line[iy, ix].ravel(), along[iy, ix].ravel()
    # Order by line, then position: positions are whole steps, so one integer key
    # sorts both at once (several times faster than a lexsort).
    steps = np.round(along / streamlines.STEP).astype(np.int64)
    span = int(np.abs(steps).max()) * 2 + 1
    seq = np.argsort(line * span + steps + span // 2, kind="stable")
    return sort_runs(image, mask, seq, line[seq], along[seq], key, order, threshold, max_length, min_length, seed, fade)
