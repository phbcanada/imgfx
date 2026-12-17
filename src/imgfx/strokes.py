"""Strokes along a vector field: the drawing shared by Hatching and Sketch Lines.

After Salisbury et al., *Orientable Textures for Image-Based Pen-and-Ink Illustration*
(1997): strokes lie on evenly spaced streamlines (`imgfx.streamlines`, Jobard and
Lefer), each line cut into strokes and gaps of jittered lengths, shown where a tone is
dark enough, thinned and thinned out where it only just is, tapered, and drawn
anti-aliased from each pixel's distance across its nearest stroke point.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

from imgfx import streamlines, warp

MIN_RUN = 3  # points (pixels): shorter visible pieces of a stroke are dropped


def turn(field, degrees):
    """The field turned counter-clockwise on screen (as Field Mask turns it)."""
    if degrees == 0:
        return field
    r = np.radians(degrees)
    c, s = np.float32(np.cos(r)), np.float32(np.sin(r))
    out = np.empty_like(field)
    out[..., 0] = field[..., 0] * c + field[..., 1] * s
    out[..., 1] = field[..., 1] * c - field[..., 0] * s
    return out


def sample_points(plane, x, y, row=4096):
    """Bilinear lookups of a plane at many points (OpenCV's remap takes rows of at most 32767)."""
    n = len(x)
    rows = -(-n // row)
    px, py = np.zeros(rows * row, np.float32), np.zeros(rows * row, np.float32)
    px[:n], py[:n] = x, y
    return warp.sample(plane, px.reshape(rows, row), py.reshape(rows, row)).ravel()[:n]


def layer(lightness, field, level, band, spacing, width, weight, dropout, length, jitter, gap, taper, wobble,
          rng, width_jitter=0.0, softness=0.0):
    """Coverage (0–1) of one layer of strokes along `field` (directions as axes).

    Strokes show where `lightness` is below `level`; over `band` below it their strength
    s goes from 0 to 1. A stroke's width there is `width` × (1 − weight + weight × s),
    and some strokes (each by its own random draw) stop where s is below dropout × that
    draw. Lengths and gaps vary by ± `jitter` of `length` and `gap`; `taper` thins the
    ends over that fraction of a stroke; `wobble` (pixels) moves strokes sideways along
    two slow waves; `width_jitter` scales each stroke's width by a random factor in
    1 ± width_jitter. `softness` shapes a stroke across its width: at 0 it is solid with
    a one-pixel anti-aliased edge (the part of each pixel within the stroke); at 1 its
    opacity rolls off smoothly (a smoothstep) from the centre line to the edge, so it
    looks about half as heavy; in between, a blend of the two (as Line Drawing's and
    Thin Edges' Softness). All sizes are pixels at the current scale."""
    h, w = lightness.shape
    ids, t, x, y = streamlines.trace_even(field, spacing, int(rng.integers(2**31)))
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
    s = np.clip((level - sample_points(lightness, x, y)) / np.float32(band), 0, 1)
    draw = rng.random(n)
    keep = in_stroke & (s > 0) & (s > dropout * draw[seg])
    # Pieces of a stroke too short to read as a line (where the tone only just reaches
    # this layer) would show as dots: drop them.
    new_run = np.ones(len(keep), bool)
    new_run[1:] = (keep[1:] != keep[:-1]) | (seg[1:] != seg[:-1]) | (line[1:] != line[:-1])
    run_id = np.cumsum(new_run) - 1
    run_len = np.bincount(run_id)
    keep &= run_len[run_id] >= max(MIN_RUN, 2 * width)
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
    if width_jitter > 0:
        half = half * np.maximum(1 + width_jitter * (2 * rng.random(n) - 1), 0)[seg]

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
    if softness > 0:
        # From the centre line to half a pixel past the edge; strokes thinner than a
        # pixel keep the faintness of their box-filtered centre.
        f = np.clip(1 - d / (hw + 0.5), 0, 1)
        soft = f * f * (3 - 2 * f) * np.minimum(2 * hw, 1)
        cov += np.float32(softness) * (soft - cov)
    out = np.zeros((h, w), np.float32)
    out[reach] = cov
    return out
