"""Ray casting solid shapes with an image wrapped onto them (Wrap Solid, Wrap Revolved).

Coordinates. The world is measured in *units* of `Camera.s` canvas pixels (half of
Size × the canvas's short side, so Size 1 with unit radii just fits the canvas),
with the object's centre at the origin, x right, y up and z towards the viewer. A shape is defined in its own *unit space*, where
its distance function lives; the object is that shape scaled by `Camera.scale` per
axis (the radii), turned by yaw (about its vertical axis), pitch (top towards the
viewer) and roll (counter-clockwise on screen), in that order, and placed on the
canvas. Rays are transformed into unit space, so non-uniform scaling keeps the
hits exact.

Cameras. Orthographic rays run straight into the screen. A perspective camera
(field of view > 0) sits on the z axis at the distance where the canvas's long
side spans the field of view, so the plane through the object's centre is shown
at the same size as with the orthographic camera, whatever the angle.

Hits are found by sphere tracing a distance function (or a bound that never
overestimates it), one ray at a time in a Numba kernel (`_trace_range`): rays
start where they enter the shape's bounding box, or just before the depth a
coarse pass (every 4th pixel) found nearby; a hit within 1/4 pixel is refined by
one Newton step along the ray, and rays where that step doesn't land on the
surface (nearly tangent ones at a silhouette) march on with a fine tolerance.
Normals are tetrahedral differences of the distance function. The shapes the
kernel knows are listed by `Shape.kind` (an algorithm file can't hand compiled
code to it, so new kinds of shape are added here). Kernels are compiled with
`nogil` and run on a thread pool; Numba's own parallel layer is not used, since
its OpenMP runtime aborts the process next to torch's. Pixels on a silhouette or
where the depth jumps (the inner edge of a torus) are traced again with 4 × 4
rays and averaged, so outlines are smooth.

The image is looked up through `warp.Pyramid` with anisotropic filtering: each
pixel's footprint is the parallelogram spanned by how far its image position moves
to the next pixel right and down (`_derivatives`: the shorter step of the two sides,
so seams and outlines don't stretch their neighbours'). On a slanted surface that
footprint is long and thin; up to MAX_ANISO lookups are spread along its length,
each filtered only to its width (`Pyramid.sample_aniso`), so the image stays sharp
across the slant while strongly shrunk regions still average instead of
shimmering. (A single lookup filtered to the footprint's length blurred the sides
of every shape.)

Shading works on premultiplied colour: colour × (ambient + diffuse × Lambert),
plus white Blinn-Phong specular and a Fresnel-like rim, both × alpha. Specular and
rim can take values above 1 (scene-referred highlights).

Resolution: the centre and Size are fractions of the canvas and everything else is
in units or angles, so proxy and full render match. Work is done in bands of rows
so a 10k render never holds more than a few full-size arrays.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
from numba import njit
from scipy.ndimage import minimum_filter

from imgfx import warp

MAX_STEPS = 160
MAX_ANISO = 8          # most texture lookups spread along a slanted surface's footprint
SUBSAMPLES = 4          # anti-aliasing rays per side on outline pixels
COARSE = 4              # spacing of the coarse pass that gives rays a head start
_BAND_PIXELS = 1 << 20  # pixels per band of rows


# Parameters shared by the wrap algorithms, in panel order after each one's own.

MAPPING_PARAMS = {
    "wrap":      {"type": "float", "default": 360.0, "min": 10.0, "max": 360.0, "step": 1.0, "label": "Wrap (°)"},
    "repeats_u": {"type": "int", "default": 1, "min": 1, "max": 16, "label": "Repeats across"},
    "repeats_v": {"type": "int", "default": 1, "min": 1, "max": 16, "label": "Repeats down"},
    "edges":     {"type": "enum", "default": "clamp", "options": list(warp.EDGES)},
}

VIEW_PARAMS = {
    "center_x": {"type": "float", "default": 0.5, "min": -0.5, "max": 1.5, "step": 0.01},
    "center_y": {"type": "float", "default": 0.5, "min": -0.5, "max": 1.5, "step": 0.01},
    "size":     {"type": "float", "default": 0.5, "min": 0.01, "max": 4.0, "step": 0.01, "label": "Size (× short side)"},
    "yaw":      {"type": "float", "default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0, "label": "Yaw (°)"},
    "pitch":    {"type": "float", "default": 15.0, "min": -180.0, "max": 180.0, "step": 1.0, "label": "Pitch (°)"},
    "roll":     {"type": "float", "default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0, "label": "Roll (°)"},
    "fov":      {"type": "float", "default": 30.0, "min": 0.0, "max": 120.0, "step": 1.0,
                 "label": "Field of view (°, 0 = flat)"},
}

SHADING_PARAMS = {
    "light_azimuth":   {"type": "float", "default": 135.0, "min": -180.0, "max": 180.0, "step": 1.0,
                        "label": "Light direction (°)"},
    "light_elevation": {"type": "float", "default": 40.0, "min": -90.0, "max": 90.0, "step": 1.0,
                        "label": "Light elevation (°)"},
    "light_color":   {"type": "color", "default": [1.0, 1.0, 1.0], "label": "Light colour"},
    "ambient":   {"type": "float", "default": 0.25, "min": 0.0, "max": 2.0, "step": 0.01},
    "ambient_color": {"type": "color", "default": [1.0, 1.0, 1.0], "label": "Ambient colour"},
    "diffuse":   {"type": "float", "default": 0.75, "min": 0.0, "max": 2.0, "step": 0.01},
    "specular":  {"type": "float", "default": 0.2, "min": 0.0, "max": 4.0, "step": 0.01},
    "shininess": {"type": "float", "default": 40.0, "min": 1.0, "max": 500.0, "step": 1.0},
    "rim":       {"type": "float", "default": 0.0, "min": 0.0, "max": 2.0, "step": 0.01},
}


# Shapes the compiled tracer knows, by `Shape.kind`, with their `Shape.params`:
SUPERQUADRIC = 0  # [p, q]: pnorm_q(pnorm_p(x, z), y) - 1 (a norm minus 1: never overestimates)
REVOLVED = 1      # [x0, x1, yc, he, r, c]: rounded trapezoid profile at radius c, spun round y


class Shape(Protocol):
    kind: int            # SUPERQUADRIC or REVOLVED
    params: np.ndarray   # float64 parameters of that kind (see above)
    half: np.ndarray     # (3,) half extent of the bounding box in unit space


# uv(p, n) -> (u, v, period): image positions as fractions (0–1 across, 0 at the
# top), from unit-space hit points and unit-space normals; `period` is the jump in
# u across a seam that runs round the shape (None if there is none).
Mapping = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, float | None]]


@dataclass(frozen=True)
class Camera:
    cx: float            # canvas pixels of the object's centre
    cy: float
    s: float             # canvas pixels per world unit
    rot: np.ndarray      # 3×3, object → world
    scale: np.ndarray    # (3,), unit space → object
    dist: float | None   # camera distance in units; None = orthographic


def rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Object → world: yaw about the vertical axis (the front turns right), then pitch
    (the top tips towards the viewer), then roll (counter-clockwise on screen)."""
    a, b, c = np.radians([yaw, pitch, roll])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ rx @ ry


def camera(width: int, height: int, center_x, center_y, size, yaw, pitch, roll, fov, scale=(1, 1, 1)) -> Camera:
    long = max(width, height)
    s = size * min(width, height) / 2
    dist = None if fov <= 0 else (long / 2 / s) / np.tan(np.radians(min(fov, 179)) / 2)
    return Camera(center_x * width, center_y * height, s, rotation(yaw, pitch, roll),
                  np.asarray(scale, np.float64), dist)


@dataclass(frozen=True)
class Shading:
    light: np.ndarray  # (3,) unit vector towards the light, world space
    ambient: float
    diffuse: float
    specular: float
    shininess: float
    rim: float
    light_color: tuple = (1.0, 1.0, 1.0)    # linear rgb of the light (diffuse, specular, rim)
    ambient_color: tuple = (1.0, 1.0, 1.0)  # linear rgb of the ambient light


def shading(light_azimuth, light_elevation, ambient, diffuse, specular, shininess, rim,
            light_color=(1.0, 1.0, 1.0), ambient_color=(1.0, 1.0, 1.0)) -> Shading:
    """Light direction: azimuth counter-clockwise on screen from the right, elevation
    from the screen plane towards the viewer. Colours are linear rgb: the light's
    tints the diffuse, specular and rim terms, the ambient colour the ambient term."""
    az, el = np.radians([light_azimuth, light_elevation])
    light = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return Shading(light, ambient, diffuse, specular, shininess, rim,
                   tuple(light_color), tuple(ambient_color))


# --- compiled distance functions and tracer -----------------------------------
# Numba with nogil, run from a thread pool (`_parallel`): Numba's own parallel
# layer would load a second OpenMP runtime next to torch's, which aborts.

_JIT = dict(nogil=True, cache=True, fastmath={"nsz", "arcp", "contract", "afn", "reassoc"})


@njit(**_JIT)
def _pnorm(a, b, p):
    a, b = abs(a), abs(b)
    if p == 2.0:
        return math.sqrt(a * a + b * b)
    m = max(a, b)
    if m == 0.0:
        return 0.0
    # m (1 + r^p)^(1/p) with r = min / max ≤ 1: two powers, in float32 (twice as fast;
    # the result only needs ~1e-6 relative precision).
    r = np.float32(min(a, b) / m)
    return m * float((np.float32(1.0) + r ** np.float32(p)) ** np.float32(1.0 / p))


@njit(**_JIT)
def _trapezoid(x, y, r1, r2, he):
    """Signed distance to the trapezoid with half widths r1 at y = -he and r2 at
    y = he, symmetric about x = 0 (Inigo Quilez, MIT)."""
    x = abs(x)
    k2x, k2y = r2 - r1, 2.0 * he
    k2k2 = max(k2x * k2x + k2y * k2y, 1e-12)
    cax = x - min(x, r1 if y < 0.0 else r2)
    cay = abs(y) - he
    f = min(max(((r2 - x) * k2x + (he - y) * k2y) / k2k2, 0.0), 1.0)
    cbx = x - r2 + k2x * f
    cby = y - he + k2y * f
    s = -1.0 if (cbx < 0.0 and cay < 0.0) else 1.0
    return s * math.sqrt(min(cax * cax + cay * cay, cbx * cbx + cby * cby))


@njit(**_JIT)
def _profile(prm, x, y):
    """Revolved profile: signed distance in the (radius - c, y) plane."""
    return _trapezoid(x, y - prm[2], prm[0], prm[1], prm[3]) - prm[4]


@njit(**_JIT)
def _sdf(kind, prm, x, y, z):
    if kind == SUPERQUADRIC:
        return _pnorm(_pnorm(x, z, prm[0]), y, prm[1]) - 1.0
    r = math.sqrt(x * x + z * z)
    c = prm[5]
    d = _profile(prm, r - c, y)
    if c > 0.0:
        d = min(d, _profile(prm, -r - c, y))
    return d


@njit(**_JIT)
def _sdf_points(kind, prm, pts, out):
    for i in range(pts.shape[0]):
        out[i] = _sdf(kind, prm, pts[i, 0], pts[i, 1], pts[i, 2])


@njit(**_JIT)
def _profile_points(prm, x, y, out):
    for i in range(x.shape[0]):
        out[i] = _profile(prm, x[i], y[i])


def sdf(shape: Shape, pts: np.ndarray) -> np.ndarray:
    """The shape's distance function at unit-space points (N×3)."""
    pts = np.ascontiguousarray(pts, np.float64).reshape(-1, 3)
    out = np.empty(len(pts))
    _sdf_points(shape.kind, np.asarray(shape.params, np.float64), pts, out)
    return out


def profile_distance(params: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A revolved shape's signed distance in its profile plane (x from the profile's centre line)."""
    x = np.ascontiguousarray(x, np.float64).ravel()
    y = np.ascontiguousarray(np.broadcast_to(y, x.shape), np.float64).ravel()
    out = np.empty(x.size)
    _profile_points(np.asarray(params, np.float64), x, y, out)
    return out


@njit(**_JIT)
def _march(kind, prm, o0, o1, o2, d0, d1, d2, speed, t, tlen, eps, steps):
    """Sphere trace from t until within eps of the surface (found) or past tlen."""
    f = 1e30
    for _ in range(steps):
        f = _sdf(kind, prm, o0 + t * d0, o1 + t * d1, o2 + t * d2)
        if f < eps:
            return True, t
        t += max(f, eps * 0.5) / speed
        if t > tlen:
            return False, t
    # Still running after all the steps: grazing; count it if close.
    return f < eps * 2.0, t


@njit(**_JIT)
def _trace_range(lo, hi, kind, prm, half, rot, scale, ortho, D, cx, cy, s, px, py, hint, margin,
                 eps, steps, hit, tout, p, nu, nw, view):
    """Trace rays lo..hi. See `trace`."""
    h = 2e-4
    for i in range(lo, hi):
        hit[i] = False
        tout[i] = np.inf
        X = (px[i] - cx) / s
        Y = -(py[i] - cy) / s
        if ortho:
            ox, oy, oz = X, Y, 0.0
            dx, dy, dz = 0.0, 0.0, -1.0
        else:
            ox, oy, oz = 0.0, 0.0, D
            n = math.sqrt(X * X + Y * Y + D * D)
            dx, dy, dz = X / n, Y / n, -D / n
        # Into unit space: rot.T, then / scale.
        u0 = (rot[0, 0] * ox + rot[1, 0] * oy + rot[2, 0] * oz) / scale[0]
        u1 = (rot[0, 1] * ox + rot[1, 1] * oy + rot[2, 1] * oz) / scale[1]
        u2 = (rot[0, 2] * ox + rot[1, 2] * oy + rot[2, 2] * oz) / scale[2]
        e0 = (rot[0, 0] * dx + rot[1, 0] * dy + rot[2, 0] * dz) / scale[0]
        e1 = (rot[0, 1] * dx + rot[1, 1] * dy + rot[2, 1] * dz) / scale[1]
        e2 = (rot[0, 2] * dx + rot[1, 2] * dy + rot[2, 2] * dz) / scale[2]
        # Bounding box slab test.
        tmin, tmax = -1e30, 1e30
        ok = True
        for k in range(3):
            o = u0 if k == 0 else (u1 if k == 1 else u2)
            d = e0 if k == 0 else (e1 if k == 1 else e2)
            hk = half[k] * 1.001 + 1e-6
            if abs(d) < 1e-30:
                if abs(o) > hk:
                    ok = False
            else:
                a, b = (-hk - o) / d, (hk - o) / d
                tmin = max(tmin, min(a, b))
                tmax = min(tmax, max(a, b))
        if not ortho:
            tmin = max(tmin, 0.0)
        if not ok or tmax <= tmin:
            continue
        start = tmin
        hv = hint[i] - margin
        if hv > start and hv < tmax:
            if _sdf(kind, prm, u0 + hv * e0, u1 + hv * e1, u2 + hv * e2) > 0.0:
                start = hv
        o0, o1, o2 = u0 + start * e0, u1 + start * e1, u2 + start * e2
        speed = math.sqrt(e0 * e0 + e1 * e1 + e2 * e2)
        tlen = tmax - start
        found, t = _march(kind, prm, o0, o1, o2, e0, e1, e2, speed, 0.0, tlen, eps, steps)
        if not found:
            continue
        # One Newton step along the ray takes the hit from within eps to the surface;
        # where that doesn't land on it (rays nearly tangent at a silhouette), march on
        # with a fine tolerance, which tells grazing misses from crossings further on.
        tol = eps * 0.04
        dt = eps / speed
        f0 = _sdf(kind, prm, o0 + t * e0, o1 + t * e1, o2 + t * e2)
        if abs(f0) >= tol:
            f1 = _sdf(kind, prm, o0 + (t + dt) * e0, o1 + (t + dt) * e1, o2 + (t + dt) * e2)
            slope = (f1 - f0) / dt
            good = False
            if slope < 0.0:
                step = -f0 / slope
                if abs(step) <= 16.0 * dt:
                    tn = t + step
                    if abs(_sdf(kind, prm, o0 + tn * e0, o1 + tn * e1, o2 + tn * e2)) < tol:
                        t = tn
                        good = True
            if not good:
                found, t = _march(kind, prm, o0, o1, o2, e0, e1, e2, speed, t, tlen, tol, steps)
                if not found:
                    continue
        if t > tlen * 1.0001:
            continue
        x, y, z = o0 + t * e0, o1 + t * e1, o2 + t * e2
        # Normal: tetrahedral differences of the distance function.
        a = _sdf(kind, prm, x + h, y - h, z - h)
        b = _sdf(kind, prm, x - h, y - h, z + h)
        c = _sdf(kind, prm, x - h, y + h, z - h)
        d = _sdf(kind, prm, x + h, y + h, z + h)
        g0, g1, g2 = a - b - c + d, -a - b + c + d, -a + b - c + d
        gl = max(math.sqrt(g0 * g0 + g1 * g1 + g2 * g2), 1e-30)
        g0, g1, g2 = g0 / gl, g1 / gl, g2 / gl
        m0, m1, m2 = g0 / scale[0], g1 / scale[1], g2 / scale[2]
        w0 = rot[0, 0] * m0 + rot[0, 1] * m1 + rot[0, 2] * m2
        w1 = rot[1, 0] * m0 + rot[1, 1] * m1 + rot[1, 2] * m2
        w2 = rot[2, 0] * m0 + rot[2, 1] * m1 + rot[2, 2] * m2
        wl = max(math.sqrt(w0 * w0 + w1 * w1 + w2 * w2), 1e-30)
        hit[i] = True
        tout[i] = start + t
        p[i, 0], p[i, 1], p[i, 2] = x, y, z
        nu[i, 0], nu[i, 1], nu[i, 2] = g0, g1, g2
        nw[i, 0], nw[i, 1], nw[i, 2] = w0 / wl, w1 / wl, w2 / wl
        view[i, 0], view[i, 1], view[i, 2] = -dx, -dy, -dz


_POOL: ThreadPoolExecutor | None = None
_THREADS = max(1, os.cpu_count() or 1)


def _parallel(fn, n: int, *args) -> None:
    """Run fn(lo, hi, *args) over 0..n in chunks on a thread pool (fn releases the GIL)."""
    global _POOL
    if n < 4096 or _THREADS == 1:
        fn(0, n, *args)
        return
    if _POOL is None:
        _POOL = ThreadPoolExecutor(_THREADS, thread_name_prefix="raycast")
    edges = np.linspace(0, n, _THREADS * 4 + 1).astype(np.int64)
    futures = [_POOL.submit(fn, int(a), int(b), *args) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    for f in futures:
        f.result()


# --- tracing ----------------------------------------------------------------

@dataclass
class Hits:
    hit: np.ndarray      # (N,) bool
    t: np.ndarray        # (N,) distance along the ray in world units (inf for misses)
    p: np.ndarray        # (M,3) unit-space hit points (M = number of hits)
    n_unit: np.ndarray   # (M,3) unit-space normals
    n: np.ndarray        # (M,3) world normals
    view: np.ndarray     # (M,3) unit vectors towards the viewer


def trace(shape: Shape, cam: Camera, px: np.ndarray, py: np.ndarray,
          t_hint: np.ndarray | None = None, margin: float = 0.0) -> Hits:
    """Cast rays through canvas points (px, py), flat arrays in pixel units.

    `t_hint` (world units along each ray, inf for none) lets marching start `margin`
    before it instead of at the bounding box, unless that point is already inside
    the shape (the hint was too late), when the ray starts at the box as usual."""
    px = np.ascontiguousarray(np.ravel(px), np.float64)
    py = np.ascontiguousarray(np.ravel(py), np.float64)
    n = px.size
    hint = (np.full(n, np.inf) if t_hint is None
            else np.ascontiguousarray(np.ravel(t_hint), np.float64))
    hit = np.zeros(n, bool)
    t = np.full(n, np.inf)
    p = np.empty((n, 3))
    nu = np.empty((n, 3))
    nw = np.empty((n, 3))
    view = np.empty((n, 3))
    eps = 0.25 / (cam.s * cam.scale.max())  # 1/4 pixel in unit space, then refined
    _parallel(_trace_range, n, shape.kind, np.asarray(shape.params, np.float64), np.asarray(shape.half, np.float64),
              np.ascontiguousarray(cam.rot, np.float64), cam.scale, cam.dist is None, float(cam.dist or 0.0),
              float(cam.cx), float(cam.cy), float(cam.s), px, py, hint, float(margin), float(eps), MAX_STEPS,
              hit, t, p, nu, nw, view)
    f32 = np.float32
    return Hits(hit, t, p[hit].astype(f32), nu[hit].astype(f32), nw[hit].astype(f32), view[hit].astype(f32))


def shade(rgba: np.ndarray, n: np.ndarray, view: np.ndarray, sh: Shading) -> np.ndarray:
    """Lit premultiplied colour (M×4) from looked-up premultiplied colour (M×4)."""
    L = sh.light.astype(np.float32)
    ndl = n @ L
    lam = np.clip(ndl, 0, None)
    out = np.empty_like(rgba)
    out[:, 3] = rgba[:, 3]
    key = np.asarray(sh.light_color, np.float32)
    amb = np.float32(sh.ambient) * np.asarray(sh.ambient_color, np.float32)
    light = amb[None, :] + (np.float32(sh.diffuse) * lam)[:, None] * key[None, :]
    extra = np.zeros(len(n), np.float32)
    if sh.specular > 0:
        hv = view + L
        hv /= np.maximum(np.linalg.norm(hv, axis=1, keepdims=True), 1e-12)
        ndh = np.clip(np.einsum("ij,ij->i", n, hv), 0, 1)
        extra += np.float32(sh.specular) * ndh ** np.float32(sh.shininess) * (ndl > 0)
    if sh.rim > 0:
        ndv = np.clip(np.einsum("ij,ij->i", n, view), 0, 1)
        extra += np.float32(sh.rim) * (1 - ndv) ** 4
    out[:, :3] = rgba[:, :3] * light + rgba[:, 3:4] * extra[:, None] * key[None, :]
    return out


# --- rendering --------------------------------------------------------------

def _wrap_diff(a: np.ndarray, period: float | None) -> np.ndarray:
    if period:
        a = a - period * np.round(a / period)
    return a


def _derivatives(X: np.ndarray, Y: np.ndarray, period: float | None) -> tuple[np.ndarray, np.ndarray]:
    """How far each pixel's image position moves one pixel right and one pixel down
    (two h×w×2 arrays, in source pixels), from a grid of positions (NaN = miss). Each
    is the shorter of the steps to either side, so seams and outlines don't stretch
    their neighbours' footprints. A direction with no hit neighbour gets the other
    one's step turned a quarter (an even footprint); with neither, one pixel."""

    def along(axis):
        dx = _wrap_diff(np.diff(X, axis=axis), period)
        dy = np.diff(Y, axis=axis)
        vec = np.stack([dx, dy], -1)
        pad = [(0, 0), (0, 0), (0, 0)]
        pad[axis] = (1, 0)
        back = np.pad(vec, pad, constant_values=np.nan)
        pad[axis] = (0, 1)
        fwd = np.pad(vec, pad, constant_values=np.nan)
        lb, lf = np.hypot(*np.moveaxis(back, -1, 0)), np.hypot(*np.moveaxis(fwd, -1, 0))
        use_f = np.isnan(lb) | (lf < lb)
        return np.where(use_f[..., None], fwd, back)

    with np.errstate(invalid="ignore"):
        du, dv = along(1), along(0)
    miss_u, miss_v = np.isnan(du[..., 0]), np.isnan(dv[..., 0])
    du = np.where((miss_u & ~miss_v)[..., None], np.stack([dv[..., 1], -dv[..., 0]], -1), du)
    dv = np.where((miss_v & ~miss_u)[..., None], np.stack([-du[..., 1], du[..., 0]], -1), dv)
    both = (miss_u & miss_v)[..., None]
    du = np.where(both, np.array([1.0, 0.0], np.float32), du)
    dv = np.where(both, np.array([0.0, 1.0], np.float32), dv)
    return du.astype(np.float32), dv.astype(np.float32)


def _depth_jumps(t: np.ndarray, hit: np.ndarray, axis: int, floor: float) -> np.ndarray:
    """Between neighbours along `axis` that both hit: True where the depth steps much
    more than on either side (one surface in front of another), not merely steeply."""
    both = hit & np.roll(hit, -1, axis=axis)
    both = np.take(both, range(hit.shape[axis] - 1), axis=axis)
    tt = np.where(hit, t, 0.0)
    d = np.abs(np.diff(tt, axis=axis))
    d = np.where(both, d, np.inf)
    pad = [(0, 0), (0, 0)]
    pad[axis] = (1, 1)
    dp = np.pad(d, pad, constant_values=np.inf)
    before = np.take(dp, range(0, d.shape[axis]), axis=axis)
    after = np.take(dp, range(2, d.shape[axis] + 2), axis=axis)
    local = np.fmin(before, after)
    local = np.where(np.isfinite(local), local, 0.0)
    return both & (d > floor + 4 * local)


def _screen_rect(shape: Shape, cam: Camera, w: int, h: int) -> tuple[int, int, int, int]:
    """Canvas pixels (x0, x1, y0, y1) that can show the shape: its bounding box's
    corners projected, plus a margin; the whole canvas if the box reaches the camera."""
    corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T * shape.half * cam.scale
    P = corners @ cam.rot.T
    if cam.dist is None:
        f = np.ones(len(P))
    else:
        depth = cam.dist - P[:, 2]
        if (depth < cam.dist * 1e-3).any():
            return 0, w, 0, h
        f = cam.dist / depth
    sx = cam.cx + P[:, 0] * f * cam.s
    sy = cam.cy - P[:, 1] * f * cam.s
    x0 = int(np.clip(np.floor(sx.min()) - 2, 0, w))
    x1 = int(np.clip(np.ceil(sx.max()) + 2, 0, w))
    y0 = int(np.clip(np.floor(sy.min()) - 2, 0, h))
    y1 = int(np.clip(np.ceil(sy.max()) + 2, 0, h))
    return x0, x1, y0, y1


def render(image: np.ndarray, shape: Shape, cam: Camera, mapping: Mapping, sh: Shading,
           repeats=(1, 1), edges: str = "clamp", width: int | None = None, height: int | None = None) -> np.ndarray:
    """The shape with `image` (rgb or premultiplied rgba) wrapped onto it, as a
    width × height premultiplied rgba array (by default the image's size)."""
    ih, iw = image.shape[:2]
    w, h = width or iw, height or ih
    src = image if image.shape[2] == 4 else np.concatenate([image, np.ones((ih, iw, 1), np.float32)], -1)
    pyr = warp.Pyramid(src, edges)
    ru, rv = repeats
    out = np.zeros((h, w, 4), np.float32)

    def lookup(hits: Hits):
        u, v, period = mapping(hits.p, hits.n_unit)
        x = (u * ru * iw - 0.5).astype(np.float32)
        y = (v * rv * ih - 0.5).astype(np.float32)
        return x, y, (period * ru * iw if period else None)

    x0, x1, y0, y1 = _screen_rect(shape, cam, w, h)
    if x1 <= x0 or y1 <= y0:
        return out
    rw = x1 - x0

    # A coarse pass every COARSE pixels gives each pixel's ray a starting point just
    # before the surface (the nearest depth among the 3 × 3 coarse rays around it).
    k = COARSE
    hc, wc = -(-(y1 - y0) // k), -(-rw // k)
    coarse = np.full((hc, wc), np.inf)
    crows = max(1, _BAND_PIXELS // max(wc, 1))
    for c0 in range(0, hc, crows):
        c1 = min(hc, c0 + crows)
        cy, cx = np.mgrid[c0:c1, 0:wc]
        coarse[c0:c1] = trace(shape, cam, x0 + cx.ravel() * k + k / 2,
                              y0 + cy.ravel() * k + k / 2).t.reshape(c1 - c0, wc)
    hint_grid = minimum_filter(coarse, size=3, mode="nearest")
    margin = 3 * k / cam.s

    rows = max(1, _BAND_PIXELS // max(rw, 1))
    edge_pix, edge_fp = [], []
    depth_jump = 3.0 / cam.s  # world units: about 3 pixels
    for r0 in range(y0, y1, rows):
        r1 = min(y1, r0 + rows)
        a0, a1 = max(y0, r0 - 1), min(y1, r1 + 1)  # one halo row each side for neighbours
        ys, xs = np.mgrid[a0:a1, x0:x1]
        hint = hint_grid[(ys - y0) // k, (xs - x0) // k]
        hits = trace(shape, cam, xs.ravel() + 0.5, ys.ravel() + 0.5, hint, margin)
        bh = a1 - a0
        hit = hits.hit.reshape(bh, rw)
        if not hit.any():
            continue
        x, y, period = lookup(hits)
        X = np.full((bh, rw), np.nan, np.float32)
        Y = np.full((bh, rw), np.nan, np.float32)
        X[hit], Y[hit] = x, y
        du, dv = _derivatives(X, Y, period)
        fp = np.maximum(np.hypot(du[..., 0], du[..., 1]), np.hypot(dv[..., 0], dv[..., 1]))
        col = pyr.sample_aniso(x, y, du[hit], dv[hit], MAX_ANISO)
        lit = shade(col, hits.n, hits.view, sh)
        band = np.zeros((bh, rw, 4), np.float32)
        band[hit] = lit
        lo, hi = r0 - a0, r0 - a0 + (r1 - r0)
        out[r0:r1, x0:x1] = band[lo:hi]

        # Outline pixels: hit differs from a 4-neighbour, or the depth jumps.
        t = hits.t.reshape(bh, rw)
        edge = np.zeros((bh, rw), bool)
        for axis in (0, 1):
            dh = np.diff(hit, axis=axis)
            e = dh | _depth_jumps(t, hit, axis, depth_jump)
            if axis == 0:
                edge[1:] |= e
                edge[:-1] |= e
            else:
                edge[:, 1:] |= e
                edge[:, :-1] |= e
        er, ec = np.nonzero(edge[lo:hi])
        if er.size:
            # Footprint of an outline pixel: the largest among its hit 3 × 3 neighbours.
            fpm = np.where(hit, fp, 0)
            pad = np.pad(fpm, 1)
            nb = np.max([pad[1 + dr + lo + er, 1 + dc + ec] for dr in (-1, 0, 1) for dc in (-1, 0, 1)], axis=0)
            edge_pix.append(np.stack([er + r0, ec + x0], -1))
            edge_fp.append(np.maximum(nb, 1.0))

    if edge_pix:
        pix = np.concatenate(edge_pix)
        efp = np.concatenate(edge_fp)
        k = SUBSAMPLES
        offs = (np.arange(k) + 0.5) / k
        oy, ox = np.meshgrid(offs, offs, indexing="ij")
        sx = (pix[:, 1:2] + ox.ravel()[None]).ravel()
        sy = (pix[:, 0:1] + oy.ravel()[None]).ravel()
        hits = trace(shape, cam, sx, sy)
        acc = np.zeros((len(sx), 4), np.float32)
        if hits.hit.any():
            x, y, _ = lookup(hits)
            col = pyr.sample(x, y, np.repeat(efp, k * k)[hits.hit])
            acc[hits.hit] = shade(col, hits.n, hits.view, sh)
        out[pix[:, 0], pix[:, 1]] = acc.reshape(len(pix), k * k, 4).mean(axis=1)
    return out


# --- shared shape helpers ---------------------------------------------------

def pnorm(a: np.ndarray, b: np.ndarray, p: float) -> np.ndarray:
    """(|a|^p + |b|^p)^(1/p), computed without overflow for large p."""
    a, b = np.abs(a), np.abs(b)
    if p == 2:
        return np.hypot(a, b)
    m = np.maximum(a, b)
    safe = np.where(m > 0, m, 1)
    return m * ((a / safe) ** p + (b / safe) ** p) ** (1 / p)


def arc_table(points: np.ndarray) -> np.ndarray:
    """Cumulative arc length (0–1) along a polyline (n×2)."""
    seg = np.hypot(*np.diff(points, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    return s / max(s[-1], 1e-12)
