"""Evenly spaced streamlines through a vector field (Flow Sort, Hatching).

`trace` follows a field from seed points about `spacing` apart, forwards and
backwards, re-reading the direction at every step (midpoint rule, one pixel per
step), and keeps lines about `spacing` apart: a line stops where it comes within
about half of `spacing` of an earlier line (after Jobard and Lefer, "Creating evenly-
spaced streamlines of arbitrary density", 1997), at the canvas edge, where the field
is zero, or when it closes on itself. Directions are followed as axes, so a field
whose sign flips (Edge Flow) gives smooth lines. Positions and `spacing` are in
pixels at the current scale; lines are placed anew at each scale.
"""

import numpy as np

from imgfx import warp

_STILL = 1e-3     # pixels; a field shorter than this has no direction
STEP = 1.0       # pixels at the current scale between streamline points
_BATCH = 4096     # seeds traced together
_FREE = np.iinfo(np.int64).max


def direction(field, x, y, px, py):
    """Unit field direction at (x, y), flipped to agree with (px, py); still: (0, 0)."""
    v = warp.sample(field, x[None, :], y[None, :])[0]
    vx, vy = v[:, 0], v[:, 1]
    length = np.hypot(vx, vy)
    moving = length > _STILL
    k = np.divide(1, length, out=np.zeros_like(length), where=moving)
    k = np.copysign(k, vx * px + vy * py + 1e-12)
    return vx * k, vy * k, moving


def trace(field, spacing, seed):
    """Trace evenly spaced streamlines. Returns (line id, t, x, y) of every point."""
    h, w = field.shape[:2]
    cell = max(spacing / 2, 0.5)
    gw, gh = int(np.ceil(w / cell)), int(np.ceil(h / cell))
    owner = np.full(gw * gh, _FREE, np.int64)  # lowest line id that reached each cell
    since = np.zeros(gw * gh, np.int64)        # step at which the owner reached it
    loop_gap = int(np.ceil(3 * cell / STEP)) + 2
    max_steps = int(2 * (w + h) / STEP)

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
        dx, dy, moving = direction(field, x0, y0, v[:, 0], v[:, 1])  # forwards: the way the field points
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
            hx, hy, _ = direction(field, x, y, px, py)
            mx, my = x + 0.5 * STEP * hx, y + 0.5 * STEP * hy
            ux, uy, moving = direction(field, mx, my, hx, hy)
            nx, ny = x + STEP * ux, y + STEP * uy
            c = cells(nx, ny)
            o = owner[c]
            alive = moving & (nx > -0.5) & (nx < w - 0.5) & (ny > -0.5) & (ny < h - 0.5)
            alive &= o >= lid                                       # not reached by an earlier line
            alive &= ~((o == lid) & (since[c] < k - loop_gap))      # not closing on itself
            lid, sign, x, y, px, py, c = (a[alive] for a in (lid, sign, nx, ny, ux, uy, c))
            np.minimum.at(owner, c, lid)
            won = owner[c] == lid
            since[c[won]] = k
            points.append((lid, sign * np.float32(k * STEP), x, y))
    ids, t, x, y = (np.concatenate(a) for a in zip(*points))
    return ids, t, x, y
