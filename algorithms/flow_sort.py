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

from imgfx import fields, warp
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

_STILL = 1e-3     # pixels; a field shorter than this has no direction
_STEP = 1.0       # pixels at the current scale between streamline points
_BATCH = 4096     # seeds traced together
_FREE = np.iinfo(np.int64).max


def _direction(field, x, y, px, py):
    """Unit field direction at (x, y), flipped to agree with (px, py); still: (0, 0)."""
    v = warp.sample(field, x[None, :], y[None, :])[0]
    vx, vy = v[:, 0], v[:, 1]
    length = np.hypot(vx, vy)
    moving = length > _STILL
    k = np.divide(1, length, out=np.zeros_like(length), where=moving)
    k = np.copysign(k, vx * px + vy * py + 1e-12)
    return vx * k, vy * k, moving


def _streamlines(field, spacing, seed):
    """Trace evenly spaced streamlines. Returns (line id, t, x, y) of every point."""
    h, w = field.shape[:2]
    cell = max(spacing / 2, 0.5)
    gw, gh = int(np.ceil(w / cell)), int(np.ceil(h / cell))
    owner = np.full(gw * gh, _FREE, np.int64)  # lowest line id that reached each cell
    since = np.zeros(gw * gh, np.int64)        # step at which the owner reached it
    loop_gap = int(np.ceil(3 * cell / _STEP)) + 2
    max_steps = int(2 * (w + h) / _STEP)

    def cells(x, y):
        cx = np.clip((x + 0.5) / cell, 0, gw - 1).astype(np.int64)
        cy = np.clip((y + 0.5) / cell, 0, gh - 1).astype(np.int64)
        return cy * gw + cx

    sx, sy = np.meshgrid(np.arange(spacing / 2 - 0.5, w - 0.5, spacing), np.arange(spacing / 2 - 0.5, h - 0.5, spacing))
    order = np.random.default_rng(seed).permutation(sx.size)
    sx, sy = sx.ravel()[order].astype(np.float32), sy.ravel()[order].astype(np.float32)
    points = []
    next_id, pos = 0, 0
    while pos < len(sx):
        # The next batch of seeds that no line has reached yet.
        bx, by = [], []
        while pos < len(sx) and sum(map(len, bx)) < _BATCH:
            cx, cy = sx[pos:pos + _BATCH], sy[pos:pos + _BATCH]
            free = owner[cells(cx, cy)] == _FREE
            bx.append(cx[free])
            by.append(cy[free])
            pos += _BATCH
        x0, y0 = np.concatenate(bx), np.concatenate(by)
        if len(x0) == 0:
            continue
        ids = np.arange(next_id, next_id + len(x0), dtype=np.int64)
        next_id += len(x0)
        v = warp.sample(field, x0[None, :], y0[None, :])[0]
        dx, dy, moving = _direction(field, x0, y0, v[:, 0], v[:, 1])  # forwards: the way the field points
        c = cells(x0, y0)
        np.minimum.at(owner, c, ids)
        points.append((ids, np.zeros(len(ids), np.float32), x0, y0))
        # Two walkers per seed: forwards (+1) and backwards (-1).
        lid = np.concatenate([ids, ids])[np.concatenate([moving, moving])]
        sign = np.concatenate([np.ones_like(x0), -np.ones_like(x0)])[np.concatenate([moving, moving])]
        x = np.concatenate([x0, x0])[np.concatenate([moving, moving])]
        y = np.concatenate([y0, y0])[np.concatenate([moving, moving])]
        px = np.concatenate([dx, -dx])[np.concatenate([moving, moving])]
        py = np.concatenate([dy, -dy])[np.concatenate([moving, moving])]
        for k in range(1, max_steps + 1):
            if len(x) == 0:
                break
            # Midpoint rule: a half step, then the full step along the direction there.
            hx, hy, _ = _direction(field, x, y, px, py)
            mx, my = x + 0.5 * _STEP * hx, y + 0.5 * _STEP * hy
            ux, uy, moving = _direction(field, mx, my, hx, hy)
            nx, ny = x + _STEP * ux, y + _STEP * uy
            c = cells(nx, ny)
            o = owner[c]
            alive = moving & (nx > -0.5) & (nx < w - 0.5) & (ny > -0.5) & (ny < h - 0.5)
            alive &= o >= lid                                       # not reached by an earlier line
            alive &= ~((o == lid) & (since[c] < k - loop_gap))      # not closing on itself
            lid, sign, x, y, px, py, c = (a[alive] for a in (lid, sign, nx, ny, ux, uy, c))
            np.minimum.at(owner, c, lid)
            won = owner[c] == lid
            since[c[won]] = k
            points.append((lid, sign * np.float32(k * _STEP), x, y))
    ids, t, x, y = (np.concatenate(a) for a in zip(*points))
    return ids, t, x, y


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
    ids, t, x, y = _streamlines(field, max(spacing, 1.0), seed)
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
    steps = np.round(along / _STEP).astype(np.int64)
    span = int(np.abs(steps).max()) * 2 + 1
    seq = np.argsort(line * span + steps + span // 2, kind="stable")
    return sort_runs(image, mask, seq, line[seq], along[seq], key, order, threshold, max_length, min_length, seed, fade)
