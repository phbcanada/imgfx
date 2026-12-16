"""Advect: carry an image along a vector field, following its flow in small steps.

Displace moves every pixel by one straight jump of its offset, so a swirling field
smears content across its curves instead of along them. Advect treats the field as
a current: content travels Amount × the field's length along it, in Steps small
steps that each re-read the direction where they land, so it follows bends. A
vortex then turns content as a true rotation, curl noise (Gradient Field "along" on
Noise) folds it like smoke or ink in water, and a burst zooms it. With 1 step it is
Displace, apart from the midpoint rule below.

Each output pixel traces its path backwards to find where its content came from,
using the midpoint rule (second-order Runge-Kutta) for each step, and is sampled
there once, so the image is never blurred by repeated resampling. Edges says what
is fetched from beyond the image, for the field and the image alike.

Resolution: vectors scale with the image and the number of steps is fixed, so each
path covers the same part of the image at every scale. Masks (scalars) can be
advected too, e.g. to stir a mask before using it, and so can labels (the nearest
pixel's id) and vector fields: Vectors says whether their offsets stay as they are
or also scale and turn with the flow (see `imgfx.warp.carry_vectors`; "turned"
swings a field's directions round a vortex with the content). Vectors has no effect
on other inputs.

At sources: a field that flows out of a point (a Radial Field burst with the
constant or fade profile, which push outwards even at the centre) tears the image
open there, and nothing flows into the tear. Tracing back from inside it, a path
reaches the point and then jumps back and forth across it, landing where its
distance happens to put it, which shows as rings, one per step ("cross", the
original behaviour). "stop" ends a path at such a point: where, within one step, the
field ahead keeps less than a quarter of its direction (or vanishes), found by
bisection and then closed in on with a few shorter steps, so a path that comes at
it slightly to one side (a spiral) still reaches it. The tear then fills evenly
with the colour at the point. It also stops paths at other points where the flow
turns round that sharply, e.g. the middle of a spinning disc, and costs a little
time for every path it stops.
"""

import cv2
import numpy as np

from imgfx import warp

NAME = "Advect"
CATEGORY = "Distort"
DESCRIPTION = "Carry the image along a vector field in small steps, following its curves (smoke, ink, vortices)."
INPUTS = {"image": ["image", "scalar", "vector", "labels"], "field": "vector"}
OUTPUT = "same"
PARAMS = {
    "amount": {"type": "float", "default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01},
    "steps":  {"type": "int", "default": 16, "min": 1, "max": 200},
    "edges":  {"type": "enum", "default": "clamp", "options": list(warp.EDGES)},
    "vectors": {"type": "enum", "default": "as they are", "options": list(warp.VECTORS)},
    "sources": {"type": "enum", "default": "cross", "options": ["cross", "stop"],
                "label": "At sources"},
}

_BISECTIONS = 10
_REFINE = 4
_KEPT = 0.25  # a step ends a path when the field ahead keeps less of its direction than this


def _turned(ax, ay, bx, by):
    """Where the field b no longer carries on along a: its part along a is less
    than _KEPT of a's length (turned round, or as good as stopped; a field that
    vanishes is a point the flow comes out of too, e.g. a burst's centre pixel,
    where the vectors on either side average out)."""
    return ax * bx + ay * by < np.float32(_KEPT) * (ax * ax + ay * ay)


def run(image, field, amount, steps, edges, vectors, sources, ctx):
    x, y = warp.grid(*image.shape[:2])
    if amount == 0:
        return np.array(image)
    k = np.float32(-amount / steps)  # backwards in time: where did this pixel's content come from?
    half = np.float32(k / 2)
    mx, my = np.empty_like(x), np.empty_like(y)
    stop = sources == "stop"
    stopped = np.zeros(x.shape, bool) if stop else None
    v = warp.sample(field, x, y, edges)
    for i in range(steps):
        if stop:
            px, py = x.copy(), y.copy()
            vsx, vsy = np.ascontiguousarray(v[..., 0]), np.ascontiguousarray(v[..., 1])
        cv2.scaleAdd(np.ascontiguousarray(v[..., 0]), float(half), x, dst=mx)
        cv2.scaleAdd(np.ascontiguousarray(v[..., 1]), float(half), y, dst=my)
        vm = warp.sample(field, mx, my, edges)
        vmx, vmy = np.ascontiguousarray(vm[..., 0]), np.ascontiguousarray(vm[..., 1])
        cv2.scaleAdd(vmx, float(k), x, dst=x)
        cv2.scaleAdd(vmy, float(k), y, dst=y)
        if stop:
            x[stopped], y[stopped] = px[stopped], py[stopped]
            # Turned round within the first half step (the source lies before the
            # midpoint), or between the midpoint's direction and where it landed.
            first = _turned(vsx, vsy, vmx, vmy) & ~stopped
            _stop_at_sources(field, edges, k, first, px, py, mx, my, vsx, vsy, x, y, stopped)
        if stop or i < steps - 1:
            v = warp.sample(field, x, y, edges)
        if stop:
            second = _turned(vmx, vmy, v[..., 0], v[..., 1]) & ~stopped
            _stop_at_sources(field, edges, k, second, px, py, x, y, vmx, vmy, x, y, stopped)
    return warp.sample_any(image, x, y, edges, vectors)


def _stop_at_sources(field, edges, k, crossed, ax, ay, bx, by, dx, dy, x, y, stopped):
    """Where `crossed`, the field along the segment from (ax, ay) to (bx, by) turns
    from along (dx, dy) to against it: move those paths to that point and mark them
    stopped (x, y and stopped change in place).

    The turn is found by bisection. A path that comes at the source a little to
    one side (a spiral, or the field's rays) turns before it gets there, so it then
    takes a few ever shorter steps of time `k` from there, stopping at each turn,
    which brings it in to the source itself."""
    if not crossed.any():
        return
    ax, ay = _bisect(field, edges, ax[crossed], ay[crossed], bx[crossed], by[crossed],
                     dx[crossed], dy[crossed])
    for j in range(1, _REFINE + 1):
        kj = np.float32(k * 0.5 ** j)
        vs = _sample_points(field, ax, ay, edges)
        mx, my = ax + kj / 2 * vs[:, 0], ay + kj / 2 * vs[:, 1]
        vm = _sample_points(field, mx, my, edges)
        ex, ey = ax + kj * vm[:, 0], ay + kj * vm[:, 1]
        ve = _sample_points(field, ex, ey, edges)
        first = _turned(vs[:, 0], vs[:, 1], vm[:, 0], vm[:, 1])
        second = ~first & _turned(vm[:, 0], vm[:, 1], ve[:, 0], ve[:, 1])
        fx, fy = _bisect(field, edges, ax[first], ay[first], mx[first], my[first],
                         vs[first, 0], vs[first, 1])
        sx, sy = _bisect(field, edges, ax[second], ay[second], ex[second], ey[second],
                         vm[second, 0], vm[second, 1])
        ax, ay = np.where(first | second, ax, ex), np.where(first | second, ay, ey)
        ax[first], ay[first] = fx, fy
        ax[second], ay[second] = sx, sy
    x[crossed], y[crossed] = ax, ay
    stopped |= crossed


def _bisect(field, edges, ax, ay, bx, by, dx, dy):
    """The point between (ax, ay) and (bx, by) where the field stops going along
    (dx, dy), to a fraction of a pixel (on the near side)."""
    for _ in range(_BISECTIONS):
        cx, cy = (ax + bx) * np.float32(0.5), (ay + by) * np.float32(0.5)
        w = _sample_points(field, cx, cy, edges)
        near = ~_turned(dx, dy, w[:, 0], w[:, 1])
        ax, ay = np.where(near, cx, ax), np.where(near, cy, ay)
        bx, by = np.where(near, bx, cx), np.where(near, by, cy)
    return ax, ay


def _sample_points(field, x, y, edges):
    """`warp.sample` at 1-D lists of positions, folded into rows (OpenCV's remap
    takes maps at most 32767 wide)."""
    n = len(x)
    if n == 0:
        return np.zeros((0, 2), np.float32)
    rows = -(-n // 4096)
    pad = rows * 4096 - n
    fx = np.pad(x, (0, pad), mode="edge").reshape(rows, 4096)
    fy = np.pad(y, (0, pad), mode="edge").reshape(rows, 4096)
    return warp.sample(field, fx, fy, edges).reshape(-1, 2)[:n]
