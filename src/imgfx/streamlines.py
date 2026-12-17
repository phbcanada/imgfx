"""Evenly spaced streamlines through a vector field (Flow Sort, Hatching, Sketch Lines).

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
from numba import njit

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



# Evenly spaced streamlines traced one at a time (Hatching, Sketch Lines) ------------

def trace_even(field, spacing, seed, test=0.5):
    """Evenly spaced streamlines traced one at a time, after Jobard and Lefer (1997).
    Returns (line id, t, x, y) of every point, as `trace` does.

    Each line is traced backwards and forwards from its seed (midpoint rule, one pixel
    per step, directions as axes) until it comes within `test` × `spacing` of another
    line or of itself, leaves the canvas or reaches a still field. New seeds are taken
    beside the lines already traced, `spacing` away on either side, and accepted where
    no line is nearer than `spacing`; when none is left, from a shuffled grid of
    candidates, so areas the lines never reach are filled too. Unlike `trace`, lines
    never overlap and stay `spacing` apart where the field allows, at least `test` ×
    `spacing` where they converge. Lines of fewer than `spacing` points are dropped.

    Sequential, so a Numba kernel."""
    field = np.ascontiguousarray(field, np.float32)
    h, w = field.shape[:2]
    spacing = float(max(spacing, 1.0))
    gx, gy = np.meshgrid(np.arange(spacing / 2 - 0.5, w - 0.5, spacing / 2),
                         np.arange(spacing / 2 - 0.5, h - 0.5, spacing / 2))
    order = np.random.default_rng(seed).permutation(gx.size)
    cand = np.stack([gx.ravel()[order], gy.ravel()[order]], 1).astype(np.float64)
    cap = int(4 * h * w / spacing) + 4 * (w + h) + 1024
    ids, t, x, y = _trace_even(field, spacing, spacing * test, cand, cap)
    return ids, t, x, y


@njit(nogil=True, cache=True)
def _sample(field, x, y):
    h, w = field.shape[0], field.shape[1]
    x = min(max(x, 0.0), w - 1.0)
    y = min(max(y, 0.0), h - 1.0)
    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    vx = ((field[y0, x0, 0] * (1 - fx) + field[y0, x1, 0] * fx) * (1 - fy)
          + (field[y1, x0, 0] * (1 - fx) + field[y1, x1, 0] * fx) * fy)
    vy = ((field[y0, x0, 1] * (1 - fx) + field[y0, x1, 1] * fx) * (1 - fy)
          + (field[y1, x0, 1] * (1 - fx) + field[y1, x1, 1] * fx) * fy)
    return vx, vy


@njit(nogil=True, cache=True)
def _direction(field, x, y, px, py):
    """Unit direction at (x, y), flipped to agree with (px, py); still: moving False."""
    vx, vy = _sample(field, x, y)
    n = np.sqrt(vx * vx + vy * vy)
    if n <= _STILL:
        return 0.0, 0.0, False
    if vx * px + vy * py < 0:
        n = -n
    return vx / n, vy / n, True


@njit(nogil=True, cache=True)
def _near(x, y, r, line, k, skip, head, nxt, pl, pk, px, py, gw, gh, cell):
    """Whether a kept point within r of (x, y) belongs to another line, or to `line`
    more than `skip` steps from step k."""
    cx, cy = int((x + 0.5) / cell), int((y + 0.5) / cell)
    r2 = r * r
    for yy in range(max(cy - 1, 0), min(cy + 2, gh)):
        for xx in range(max(cx - 1, 0), min(cx + 2, gw)):
            p = head[yy * gw + xx]
            while p >= 0:
                dx, dy = px[p] - x, py[p] - y
                if dx * dx + dy * dy < r2 and (pl[p] != line or abs(pk[p] - k) > skip):
                    return True
                p = nxt[p]
    return False


@njit(nogil=True, cache=True)
def _trace_even(field, dsep, dtest, cand, cap):
    h, w = field.shape[0], field.shape[1]
    cell = dsep
    gw, gh = int(np.ceil((w + 1) / cell)) + 1, int(np.ceil((h + 1) / cell)) + 1
    head = np.full(gw * gh, -1, np.int64)     # kept points, as a linked list per grid cell
    nxt = np.full(cap, -1, np.int64)
    px = np.empty(cap, np.float64)
    py = np.empty(cap, np.float64)
    pl = np.empty(cap, np.int64)
    pk = np.empty(cap, np.int64)
    n = 0
    skip = int(np.ceil(3 * dsep)) + 2         # own points this many steps away don't count
    max_steps = 2 * (w + h)
    bx = np.empty(2 * max_steps, np.float64)  # the line being traced, not yet kept
    by = np.empty(2 * max_steps, np.float64)
    bk = np.empty(2 * max_steps, np.int64)
    qa = np.empty(cap, np.int64)              # kept lines whose sides are still to seed:
    qb = np.empty(cap, np.int64)              # next point and end of each
    qs = np.empty(cap, np.int64)              # and its first point
    qh, qt = 0, 0
    line, ci = 0, 0
    while True:
        # A seed beside a kept line if one is left, else the next grid candidate.
        found = False
        sx, sy = 0.0, 0.0
        while qh < qt and not found:
            i = qa[qh]
            if i >= qb[qh]:
                qh += 1
                continue
            qa[qh] = i + 3
            j0, j1 = max(i - 1, qs[qh]), min(i + 1, qb[qh] - 1)
            tx, ty = px[j1] - px[j0], py[j1] - py[j0]
            tn = np.sqrt(tx * tx + ty * ty)
            if tn == 0:
                continue
            for side in (1.0, -1.0):
                cx = px[i] - side * ty / tn * dsep
                cy = py[i] + side * tx / tn * dsep
                if cx <= -0.5 or cy <= -0.5 or cx >= w - 0.5 or cy >= h - 0.5:
                    continue
                if not _near(cx, cy, dsep * 0.999, -1, 0, 0, head, nxt, pl, pk, px, py, gw, gh, cell):
                    sx, sy = cx, cy
                    found = True
                    break
        while not found and ci < cand.shape[0]:
            cx, cy = cand[ci, 0], cand[ci, 1]
            ci += 1
            if not _near(cx, cy, dsep * 0.999, -1, 0, 0, head, nxt, pl, pk, px, py, gw, gh, cell):
                sx, sy = cx, cy
                found = True
        if not found:
            break
        v0x, v0y = _sample(field, sx, sy)
        d0x, d0y, moving = _direction(field, sx, sy, v0x, v0y)
        if not moving:
            continue
        # Backwards (negative steps), then forwards.
        nb = 0
        for sgn in (-1, 1):
            x, y = sx, sy
            ppx, ppy = sgn * d0x, sgn * d0y
            for k in range(1, max_steps + 1):
                hx, hy, m1 = _direction(field, x, y, ppx, ppy)
                if not m1:
                    break
                ux, uy, m2 = _direction(field, x + 0.5 * STEP * hx, y + 0.5 * STEP * hy, hx, hy)
                if not m2:
                    break
                nx_, ny_ = x + STEP * ux, y + STEP * uy
                if nx_ <= -0.5 or ny_ <= -0.5 or nx_ >= w - 0.5 or ny_ >= h - 0.5:
                    break
                kk = sgn * k
                if _near(nx_, ny_, dtest, line, kk, skip, head, nxt, pl, pk, px, py, gw, gh, cell):
                    break
                hit = False                   # itself: its points are not in the grid yet
                for q in range(nb):
                    if abs(bk[q] - kk) > skip:
                        ex, ey = bx[q] - nx_, by[q] - ny_
                        if ex * ex + ey * ey < dtest * dtest:
                            hit = True
                            break
                if hit:
                    break
                bx[nb], by[nb], bk[nb] = nx_, ny_, kk
                nb += 1
                x, y, ppx, ppy = nx_, ny_, ux, uy
        if n + nb + 1 > cap:
            break
        if nb + 1 < dsep:
            continue
        # Keep the line, in order of t (the seed at t = 0), and add it to the grid.
        start = n
        order = np.argsort(bk[:nb])
        seeded = False
        for q in range(nb + 1):
            if not seeded and (q == nb or bk[order[q]] > 0):
                ex, ey, ek = sx, sy, 0
                seeded = True
            else:
                o = order[q - 1] if seeded else order[q]
                ex, ey, ek = bx[o], by[o], bk[o]
            px[n], py[n], pl[n], pk[n] = ex, ey, line, ek
            c = int((ey + 0.5) / cell) * gw + int((ex + 0.5) / cell)
            nxt[n] = head[c]
            head[c] = n
            n += 1
        qa[qt], qb[qt], qs[qt] = start, n, start
        qt += 1
        line += 1
    return (pl[:n].copy(), (pk[:n] * STEP).astype(np.float32), px[:n].astype(np.float32),
            py[:n].astype(np.float32))
