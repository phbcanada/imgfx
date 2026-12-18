"""Strokes along a vector field: the drawing behind Sketch Lines.

After Salisbury et al., *Orientable Textures for Image-Based Pen-and-Ink Illustration*
(1997): strokes lie on evenly spaced streamlines (`imgfx.streamlines`, Jobard and
Lefer), each line cut into strokes and gaps of jittered lengths, shown where a tone is
dark enough, thinned and thinned out where it only just is, and tapered. Each piece of a
stroke is drawn on its own, anti-aliased from each pixel's distance to it, and pieces
combine as ink does (1 − ∏(1 − a)), so strokes wider than their spacing overlap and
build up, as airbrush passes do, instead of cutting each other off.
"""

import numpy as np
from numba import njit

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


def layer(lightness, field, level, band, spacing, width, weight, dropout, length, jitter, gap, taper,
          rng, width_jitter=0.0, softness=0.0, opacity=1.0):
    """Coverage (0–1) of one layer of strokes along `field` (directions as axes).

    Strokes show where `lightness` is below `level`; over `band` below it their strength
    s goes from 0 to 1. A stroke's width there is `width` × (1 − weight + weight × s),
    and some strokes (each by its own random draw) stop where s is below dropout × that
    draw. Lengths and gaps vary by ± `jitter` of `length` and `gap`; `taper` thins the
    ends over that fraction of a stroke; `width_jitter` scales each stroke's width by a
    random factor in 1 ± width_jitter. `softness` shapes a stroke across its width: at 0
    it is solid with a one-pixel anti-aliased edge (the part of each pixel within the
    stroke); at 1 its opacity rolls off smoothly (a smoothstep) from the centre line to
    the edge, so it looks about half as heavy; in between, a blend of the two. Each piece
    of a stroke is drawn at `opacity` and pieces combine as ink, so where they overlap
    they build up (two at 0.3 give 0.51). All sizes are pixels at the current scale."""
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
    # Scraps of a stroke (where the tone only just reaches this layer) would show as
    # dots: drop pieces shorter than twice the width, unless a piece is at least half
    # its stroke, so short, wide strokes still show.
    new_run = np.ones(len(keep), bool)
    new_run[1:] = (keep[1:] != keep[:-1]) | (seg[1:] != seg[:-1]) | (line[1:] != line[:-1])
    run_id = np.cumsum(new_run) - 1
    run_len = np.bincount(run_id)
    shortest = np.maximum(MIN_RUN, np.minimum(2 * width, 0.5 * stroke[seg]))
    keep &= run_len[run_id] >= shortest
    if not keep.any():
        return np.zeros((h, w), np.float32)
    half = 0.5 * width * (1 - weight + weight * s)
    if taper > 0:
        e = taper * stroke[seg] / 2
        f = np.clip(np.minimum(u, stroke[seg] - u) / np.maximum(e, 1e-3), 0, 1)
        half *= f * (2 - f)
    if width_jitter > 0:
        half = half * np.maximum(1 + width_jitter * (2 * rng.random(n) - 1), 0)[seg]

    # The pieces: runs of kept points, each drawn on its own.
    idx = np.flatnonzero(keep)
    piece_start = np.flatnonzero(new_run[idx] | np.r_[True, np.diff(idx) > 1])
    piece_end = np.r_[piece_start[1:], len(idx)]
    clear = _draw(x[idx].astype(np.float64), y[idx].astype(np.float64), half[idx].astype(np.float64),
                  piece_start.astype(np.int64), piece_end.astype(np.int64), h, w, float(softness),
                  float(opacity))
    return (1 - clear).astype(np.float32)


@njit(nogil=True, cache=True)
def _draw(x, y, half, starts, stops, h, w, softness, opacity):
    """1 − coverage of pieces of strokes: polylines through (x, y) with half-widths
    `half`, points [starts[k], stops[k]) for piece k. Each piece's coverage at a pixel is
    the most any of its segments gives (a capsule, half-width interpolated along it);
    each is drawn at `opacity`, and pieces combine as ink, by multiplying 1 − coverage."""
    clear = np.ones((h, w), np.float64)
    local = np.zeros((h, w), np.float64)
    for k in range(starts.shape[0]):
        a, b = starts[k], stops[k]
        x0, x1, y0, y1, hm = 1e18, -1e18, 1e18, -1e18, 0.0
        for i in range(a, b):
            x0 = min(x0, x[i]); x1 = max(x1, x[i]); y0 = min(y0, y[i]); y1 = max(y1, y[i]); hm = max(hm, half[i])
        if hm <= 0:
            continue
        r = hm + 1.0
        bx0 = max(int(np.floor(x0 - r)), 0); bx1 = min(int(np.ceil(x1 + r)), w - 1)
        by0 = max(int(np.floor(y0 - r)), 0); by1 = min(int(np.ceil(y1 + r)), h - 1)
        if bx0 > bx1 or by0 > by1:
            continue
        # Segments between points a stride apart (wide strokes need fewer, as their
        # outline bends slowly); a single point is a dot.
        stride = max(1, int(hm / 4))
        i = a
        while True:
            j = min(i + stride, b - 1)
            ax, ay, ha = x[i], y[i], half[i]
            dx, dy, dh = x[j] - ax, y[j] - ay, half[j] - ha
            ll = dx * dx + dy * dy
            rr = max(ha, half[j]) + 1.0
            px0 = max(int(np.floor(min(ax, x[j]) - rr)), 0); px1 = min(int(np.ceil(max(ax, x[j]) + rr)), w - 1)
            py0 = max(int(np.floor(min(ay, y[j]) - rr)), 0); py1 = min(int(np.ceil(max(ay, y[j]) + rr)), h - 1)
            for py in range(py0, py1 + 1):
                for px in range(px0, px1 + 1):
                    ex, ey = px - ax, py - ay
                    f = 0.0
                    if ll > 0:
                        f = min(max((ex * dx + ey * dy) / ll, 0.0), 1.0)
                    cx, cy = ex - f * dx, ey - f * dy
                    d = np.sqrt(cx * cx + cy * cy)
                    hw = ha + f * dh
                    cov = min(max(hw + 0.5 - d, 0.0), 1.0) - min(max(0.5 - hw - d, 0.0), 1.0)
                    if softness > 0:
                        g = min(max(1.0 - d / (hw + 0.5), 0.0), 1.0)
                        cov += softness * (g * g * (3.0 - 2.0 * g) * min(2.0 * hw, 1.0) - cov)
                    if cov > local[py, px]:
                        local[py, px] = cov
            if j >= b - 1:
                break
            i = j
        for py in range(by0, by1 + 1):
            for px in range(bx0, bx1 + 1):
                c = local[py, px]
                if c > 0:
                    clear[py, px] *= 1.0 - opacity * c
                    local[py, px] = 0.0
    return clear
