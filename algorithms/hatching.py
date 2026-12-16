"""Hatching: pen or pencil strokes along a vector field, layered by tone into cross-hatching.

After Salisbury et al., *Orientable Textures for Image-Based Pen-and-Ink Illustration*
(1997), and the tonal art maps of Praun et al., *Real-Time Hatching* (2001): a tone
image says how dark each area should be, a direction field says which way strokes
run, and darker tones get more layers of strokes at other angles.

Tone is an image's perceptual lightness (OKLab lightness with Ottosson's toe,
`color.toe`, as in Gradient Map and Light) or a scalar's value as it is (1 = paper,
0 = darkest). Tone range is the lightness band hatching covers: lighter than its
high end gets no ink, and the band is split evenly between the Layers, each starting
where the one before has reached full strength. So with 3 layers, the lightest third
of the band has one layer of strokes, the middle third adds a second, and the darkest
third a third; below the low end all are at full strength.

Each layer follows the field turned by its angle (layer 1 by none; Angle 2, 3 and 4
counter-clockwise on screen; directions are axes, so ±90° are the same). Its strokes
lie on evenly spaced streamlines (`imgfx.streamlines`, Jobard and Lefer), Spacing
apart, each line cut into strokes of Length with Gap between them; Length jitter
varies both by up to that fraction, and each line starts at a random point in its
first stroke, so ends don't line up. Within a layer's share of the band its strength
s goes from 0 to 1: a stroke's width there is Width × (1 − Weight by tone +
Weight by tone × s), and with Dropout some strokes (each by its own random draw)
stop where s is below Dropout × that draw, so lighter parts have fewer strokes as
well as thinner ones. Taper thins each stroke's ends over that fraction of its length
(half at each end), and Wobble moves strokes sideways by up to that many pixels along
two slow waves, so they look drawn by hand.

Strokes are drawn anti-aliased: each pixel takes the nearest point of a visible
stroke and its distance across the stroke, and its coverage is the part of the pixel
within the stroke's width (a 1-pixel box filter), so strokes thinner than a pixel
fade instead of breaking up. Widths up to Spacing are drawn correctly; wider strokes
overlap their neighbours and may show seams. Layers combine as ink does: coverage
1 − ∏(1 − aₖ). The output is rgba ink of Color (premultiplied), as Line Drawing's:
composite it over paper or the photo, or connect it to a mask input for its alpha. An
rgba tone image's alpha limits the ink.

Resolution: Spacing, Width, Length, Gap and Wobble are spatial and the field scales
with the image, so a proxy shows the same density, angles and weight of hatching as
the full render, but streamlines are traced anew at each scale, so not the same
strokes. Spacing is at least 1.5 pixels at the current scale. Each layer takes
about 0.8 s on a 2000 px proxy at the default Spacing (tracing and the nearest-point
transform), so closer Spacing and more layers are slower.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

from imgfx import streamlines, warp
from imgfx.color import rgb_to_oklab, toe
from imgfx.filters import unpremultiply

NAME = "Hatching"
CATEGORY = "Extract"
DESCRIPTION = "Pen or pencil strokes along a vector field, more layers crossing where the tone is darker."
INPUTS = {"tone": ["image", "scalar"], "field": "vector"}
OUTPUT = "rgba"
PARAMS = {
    "color":    {"type": "color", "default": [0.0, 0.0, 0.0]},
    "layers":   {"type": "int", "default": 3, "min": 1, "max": 4},
    "angle_2":  {"type": "angle", "default": 90.0, "min": -90.0, "max": 90.0, "step": 1.0, "label": "Angle 2"},
    "angle_3":  {"type": "angle", "default": 45.0, "min": -90.0, "max": 90.0, "step": 1.0, "label": "Angle 3"},
    "angle_4":  {"type": "angle", "default": -45.0, "min": -90.0, "max": 90.0, "step": 1.0, "label": "Angle 4"},
    "tone_range": {"type": "range", "default": [0.1, 0.8], "min": 0.0, "max": 1.0, "step": 0.01,
                 "label": "Tone range"},
    "spacing":  {"type": "float", "default": 14.0, "min": 2.0, "max": 400.0, "step": 0.5, "spatial": True,
                 "label": "Spacing (px)"},
    "width":    {"type": "float", "default": 4.0, "min": 0.2, "max": 100.0, "step": 0.1, "spatial": True,
                 "label": "Width (px)"},
    "weight":   {"type": "float", "default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01, "label": "Weight by tone"},
    "dropout":  {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
    "length":   {"type": "float", "default": 160.0, "min": 4.0, "max": 4000.0, "step": 1.0, "spatial": True,
                 "label": "Length (px)"},
    "jitter":   {"type": "float", "default": 0.5, "min": 0.0, "max": 0.9, "step": 0.01, "label": "Length jitter"},
    "gap":      {"type": "float", "default": 16.0, "min": 0.0, "max": 2000.0, "step": 1.0, "spatial": True,
                 "label": "Gap (px)"},
    "taper":    {"type": "float", "default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01},
    "wobble":   {"type": "float", "default": 2.0, "min": 0.0, "max": 50.0, "step": 0.1, "spatial": True,
                 "label": "Wobble (px)"},
    "seed":     {"type": "seed", "default": 1},
}

_MIN_SPACING = 1.5  # pixels at the current scale
_MIN_RUN = 3        # points (pixels): shorter visible pieces of a stroke are dropped


def run(tone, field, color, layers, angle_2, angle_3, angle_4, tone_range, spacing, width, weight, dropout, length,
        jitter, gap, taper, wobble, seed, ctx):
    h, w = field.shape[:2]
    if tone.ndim == 2:
        lightness, alpha = np.asarray(tone, np.float32), None
    else:
        rgb, alpha = unpremultiply(tone)
        lightness = toe(rgb_to_oklab(np.maximum(rgb, 0))[..., 0]).astype(np.float32)
    low, high = tone_range
    band = max(high - low, 1e-4) / layers
    angles = (0.0, angle_2, angle_3, angle_4)[:layers]
    clear = np.ones((h, w), np.float32)  # 1 − coverage so far
    for k, a in enumerate(angles):
        level = high - k * band
        if not (lightness < level).any():
            continue
        rng = np.random.default_rng([seed, k])
        cover = _layer(lightness, _turn(field, a), level, band, max(spacing, _MIN_SPACING), width, weight,
                       dropout, max(length, 1.0), jitter, gap, taper, wobble, rng)
        clear *= 1 - cover
    ink = 1 - clear
    if alpha is not None:
        ink *= alpha
    out = np.empty((h, w, 4), np.float32)
    out[..., :3] = ink[..., None] * np.asarray(color, np.float32)
    out[..., 3] = ink
    return out


def _turn(field, degrees):
    """The field turned counter-clockwise on screen (as Field Mask turns it)."""
    if degrees == 0:
        return field
    r = np.radians(degrees)
    c, s = np.float32(np.cos(r)), np.float32(np.sin(r))
    out = np.empty_like(field)
    out[..., 0] = field[..., 0] * c + field[..., 1] * s
    out[..., 1] = field[..., 1] * c - field[..., 0] * s
    return out


def _sample_points(plane, x, y, row=4096):
    """Bilinear lookups of a plane at many points (OpenCV's remap takes rows of at most 32767)."""
    n = len(x)
    rows = -(-n // row)
    px, py = np.zeros(rows * row, np.float32), np.zeros(rows * row, np.float32)
    px[:n], py[:n] = x, y
    return warp.sample(plane, px.reshape(rows, row), py.reshape(rows, row)).ravel()[:n]


def _layer(lightness, field, level, band, spacing, width, weight, dropout, length, jitter, gap, taper, wobble,
           rng):
    """Coverage (0–1) of one layer of strokes."""
    h, w = lightness.shape
    ids, t, x, y = streamlines.trace(field, spacing, int(rng.integers(2**31)))
    if len(ids) == 0:
        return np.zeros((h, w), np.float32)
    order = np.lexsort((t, ids))
    ids, t, x, y = ids[order], t[order], x[order], y[order]
    _, start, counts = np.unique(ids, return_index=True, return_counts=True)
    nl = len(start)
    line = np.repeat(np.arange(nl), counts)
    end = start + counts - 1
    along = t - t[start][line]                     # arc length from the line's start (1 px steps)

    # Tangents by central differences within each line (one-sided at the ends).
    prev = np.arange(len(x)) - 1
    nxt = np.arange(len(x)) + 1
    prev[start] = start
    nxt[end] = end
    tx, ty = x[nxt] - x[prev], y[nxt] - y[prev]
    norm = np.hypot(tx, ty)
    norm[norm == 0] = 1
    tx, ty = tx / norm, ty / norm

    # Cut every line into strokes and gaps of jittered lengths: segments laid end to end
    # along one global axis, enough per line to cover it from a random start.
    lo = 1 - jitter
    per_line = np.ceil((along[end] + 2 * (length + gap)) / max(lo * (length + gap), 1.0)).astype(np.int64) + 1
    n = int(per_line.sum())
    stroke = np.maximum(length * (1 + jitter * (2 * rng.random(n) - 1)), 1.0)
    space = gap * (1 + jitter * (2 * rng.random(n) - 1))
    period = stroke + space
    ends = np.cumsum(period)
    first = np.concatenate([[0], np.cumsum(per_line)[:-1]])
    line_origin = ends[first] - period[first] + rng.random(nl) * period[first]
    pos = line_origin[line] + along
    seg = np.searchsorted(ends, pos, side="right")
    u = pos - (ends[seg] - period[seg])            # position within its segment
    in_stroke = u < stroke[seg]

    # Strength of this layer at each point, and which strokes show there.
    s = np.clip((level - _sample_points(lightness, x, y)) / np.float32(band), 0, 1)
    draw = rng.random(n)
    keep = in_stroke & (s > 0) & (s > dropout * draw[seg])
    # Pieces of a stroke too short to read as a line (where the tone only just reaches
    # this layer) would show as dots: drop them.
    new_run = np.ones(len(keep), bool)
    new_run[1:] = (keep[1:] != keep[:-1]) | (seg[1:] != seg[:-1]) | (line[1:] != line[:-1])
    run_id = np.cumsum(new_run) - 1
    run_len = np.bincount(run_id)
    keep &= run_len[run_id] >= max(_MIN_RUN, 2 * width)
    if not keep.any():
        return np.zeros((h, w), np.float32)
    x, y, tx, ty, s, u, seg = (a[keep] for a in (x, y, tx, ty, s, u, seg))
    half = 0.5 * width * (1 - weight + weight * s)
    if taper > 0:
        e = taper * stroke[seg] / 2
        f = np.clip(np.minimum(u, stroke[seg] - u) / np.maximum(e, 1e-3), 0, 1)
        half *= f * (2 - f)
    if wobble > 0:
        p1, p2 = rng.random(n) * 2 * np.pi, rng.random(n) * 2 * np.pi
        off = wobble * (0.7 * np.sin(2 * np.pi * u / (0.9 * length) + p1[seg])
                        + 0.3 * np.sin(2 * np.pi * u / (0.37 * length) + p2[seg]))
        x, y = x - ty * off, y + tx * off

    # Each pixel takes its nearest stroke point (the widest, where several round to one
    # pixel) and measures its distance across the stroke, plus any distance past the
    # point's half step along it.
    ix, iy = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
    inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    by_width = np.argsort(half[inside], kind="stable")
    idx = np.flatnonzero(inside)[by_width]
    owner = np.full(h * w, -1, np.int64)
    owner[iy[idx] * w + ix[idx]] = idx
    owner = owner.reshape(h, w)
    if (owner < 0).all():
        return np.zeros((h, w), np.float32)
    dist, (ny, nx) = distance_transform_edt(owner < 0, return_indices=True)
    near = owner[ny, nx]
    reach = dist <= half.max() + 1.5
    q = near[reach]
    gy, gx = np.nonzero(reach)
    dx, dy = gx - x[q], gy - y[q]
    a = dx * tx[q] + dy * ty[q]
    across = dx * ty[q] - dy * tx[q]
    d = np.sqrt(across * across + np.maximum(np.abs(a) - 0.5, 0) ** 2)
    hw = half[q]
    cov = np.clip(hw + 0.5 - d, 0, 1) - np.clip(0.5 - hw - d, 0, 1)
    out = np.zeros((h, w), np.float32)
    out[reach] = cov
    return out
