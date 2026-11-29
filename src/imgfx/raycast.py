"""Ray casting solid shapes with an image wrapped onto them (Wrap Solid, Wrap Revolved).

Coordinates. The world is measured in *units* of `Camera.s` canvas pixels (half of
Size × the canvas's short side, so Size 1 with unit radii just fits the canvas), with the object's centre at the origin, x right,
y up and z towards the viewer. A shape is defined in its own *unit space*, where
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
overestimates it), starting where the ray enters the shape's bounding box and
processing only the rays still running. Normals are central differences of the
distance function. Pixels on a silhouette or where the depth jumps (the inner edge
of a torus) are traced again with 4 × 4 rays and averaged, so outlines are smooth.

The image is looked up through `warp.Pyramid`, with each pixel's footprint taken
from how far its image position moves to its neighbours (the smaller of the two
sides, so seams and outlines don't blur their neighbours), so strongly shrunk
regions near a silhouette average instead of shimmering.

Shading works on premultiplied colour: colour × (ambient + diffuse × Lambert),
plus white Blinn-Phong specular and a Fresnel-like rim, both × alpha. Specular and
rim can take values above 1 (scene-referred highlights).

Resolution: the centre and Size are fractions of the canvas and everything else is
in units or angles, so proxy and full render match. Work is done in bands of rows
so a 10k render never holds more than a few full-size arrays.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np
from scipy.ndimage import minimum_filter

from imgfx import warp

MAX_STEPS = 160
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
    "ambient":   {"type": "float", "default": 0.25, "min": 0.0, "max": 2.0, "step": 0.01},
    "diffuse":   {"type": "float", "default": 0.75, "min": 0.0, "max": 2.0, "step": 0.01},
    "specular":  {"type": "float", "default": 0.2, "min": 0.0, "max": 4.0, "step": 0.01},
    "shininess": {"type": "float", "default": 40.0, "min": 1.0, "max": 500.0, "step": 1.0},
    "rim":       {"type": "float", "default": 0.0, "min": 0.0, "max": 2.0, "step": 0.01},
}


class Shape(Protocol):
    half: np.ndarray  # (3,) half extent of the bounding box in unit space

    def sdf(self, p: np.ndarray) -> np.ndarray:
        """Distance (or a lower bound) from unit-space points (N×3) to the surface, < 0 inside."""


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


def shading(light_azimuth, light_elevation, ambient, diffuse, specular, shininess, rim) -> Shading:
    """Light direction: azimuth counter-clockwise on screen from the right, elevation
    from the screen plane towards the viewer."""
    az, el = np.radians([light_azimuth, light_elevation])
    light = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return Shading(light, ambient, diffuse, specular, shininess, rim)


# --- tracing ----------------------------------------------------------------

def _rays(cam: Camera, px: np.ndarray, py: np.ndarray):
    """World ray origins and unit directions (N×3, float64) through canvas points."""
    X = (px - cam.cx) / cam.s
    Y = -(py - cam.cy) / cam.s
    n = X.size
    if cam.dist is None:
        o = np.stack([X, Y, np.zeros(n)], -1)
        d = np.tile([0.0, 0.0, -1.0], (n, 1))
    else:
        o = np.tile([0.0, 0.0, cam.dist], (n, 1))
        d = np.stack([X, Y, np.full(n, -cam.dist)], -1)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
    return o, d


@dataclass
class Hits:
    hit: np.ndarray      # (N,) bool
    t: np.ndarray        # (N,) distance along the ray in world units (inf for misses)
    p: np.ndarray        # (M,3) unit-space hit points (M = number of hits)
    n_unit: np.ndarray   # (M,3) unit-space normals
    n: np.ndarray        # (M,3) world normals
    view: np.ndarray     # (M,3) unit vectors towards the viewer


_TETRA = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], np.float32)


def _normals(shape: Shape, p: np.ndarray) -> np.ndarray:
    """Unit gradients of the distance function, from four samples on a tetrahedron."""
    h = np.float32(2e-4)
    g = np.zeros_like(p)
    for k in _TETRA:
        g += k * shape.sdf(p + h * k)[:, None]
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    return g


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


def _march(shape: Shape, o, d, speed, tlen, rays, t, eps, steps):
    """Sphere trace the given rays (indices) from their current t until within `eps`
    of the surface or past `tlen`. Returns (found, t) for all rays; others unchanged."""
    found = np.zeros(len(o), bool)
    t = t.copy()
    act = np.asarray(rays)
    ao, ad, at, asp, alen = o[act], d[act], t[act], speed[act], tlen[act]
    dist = np.zeros(0, np.float32)
    for _ in range(steps):
        dist = shape.sdf(ao + at[:, None] * ad)
        done = dist < eps
        if done.any():
            found[act[done]] = True
            t[act[done]] = at[done]
        at = at + np.maximum(dist, eps * 0.5) / asp
        keep = ~done & (at <= alen)
        if not keep.all():
            act, ao, ad, at, asp, alen, dist = (x[keep] for x in (act, ao, ad, at, asp, alen, dist))
        if act.size == 0:
            break
    else:
        # Rays still running after all the steps graze the surface: count the close ones.
        close = dist < eps * 2
        found[act[close]] = True
        t[act[close]] = at[close]
    return found, t


def trace(shape: Shape, cam: Camera, px: np.ndarray, py: np.ndarray,
          t_hint: np.ndarray | None = None, margin: float = 0.0) -> Hits:
    """Cast rays through canvas points (px, py), flat arrays in pixel units.

    `t_hint` (world units along each ray, inf for none) lets marching start `margin`
    before it instead of at the bounding box, unless that point is already inside
    the shape (the hint was too late), when the ray starts at the box as usual."""
    px, py = np.ravel(px).astype(np.float64), np.ravel(py).astype(np.float64)
    n = px.size
    o, d = _rays(cam, px, py)
    inv_rot = cam.rot.T
    ou = (o @ inv_rot.T) / cam.scale
    du = (d @ inv_rot.T) / cam.scale
    # Bounding box slab test, in unit space.
    half = np.asarray(shape.half, np.float64) * 1.001 + 1e-6
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / du
        t0 = (-half - ou) * inv
        t1 = (half - ou) * inv
    t0 = np.where(np.isnan(t0), -np.inf, t0)
    t1 = np.where(np.isnan(t1), np.inf, t1)
    tmin = np.minimum(t0, t1).max(axis=1)
    tmax = np.maximum(t0, t1).min(axis=1)
    if cam.dist is not None:
        tmin = np.maximum(tmin, 0.0)
    idx = np.flatnonzero(tmax > tmin)

    t_hit = np.full(n, np.inf)
    hit = np.zeros(n, bool)
    if idx.size:
        # Re-base each ray at the box so float32 marching keeps its precision.
        start = tmin[idx]
        if t_hint is not None:
            hint = np.ravel(t_hint)[idx] - margin
            use = np.flatnonzero(np.isfinite(hint) & (hint > start) & (hint < tmax[idx]))
            if use.size:
                cand = hint[use]
                pc = (ou[idx[use]] + cand[:, None] * du[idx[use]]).astype(np.float32)
                ok = shape.sdf(pc) > 0
                start[use[ok]] = cand[ok]
        o2 = (ou[idx] + start[:, None] * du[idx]).astype(np.float32)
        d2 = du[idx].astype(np.float32)
        speed = np.linalg.norm(d2, axis=1)
        tlen = (tmax[idx] - start).astype(np.float32)
        t = np.zeros(idx.size, np.float32)
        eps = np.float32(0.25 / (cam.s * cam.scale.max()))  # 1/4 pixel, then refined
        found, t = _march(shape, o2, d2, speed, tlen, np.arange(idx.size), t, eps, MAX_STEPS)
        # One Newton step along each ray takes hits from within 1/4 pixel to the surface.
        # Where it doesn't land close by (rays nearly tangent to the surface, at a
        # silhouette), marching goes on with a fine tolerance, which tells rays that
        # only pass close by (misses) from those that cross further on.
        g = np.flatnonzero(found)
        if g.size:
            og, dg, tg = o2[g], d2[g], t[g]
            dt = eps / speed[g]
            f0 = shape.sdf(og + tg[:, None] * dg)
            f1 = shape.sdf(og + (tg + dt)[:, None] * dg)
            slope = (f1 - f0) / dt
            with np.errstate(divide="ignore", invalid="ignore"):
                step = np.where(slope < 0, -f0 / slope, np.inf)
            tol = eps * 0.04
            on = np.abs(f0) < tol
            ok = on | (np.abs(step) <= 16 * dt)
            tn = tg + np.where(ok & ~on, step, 0).astype(np.float32)
            chk = np.flatnonzero(ok & ~on)
            if chk.size:  # the step must land on the surface, not beside a grazing ray
                ok[chk] = np.abs(shape.sdf(og[chk] + tn[chk, None] * dg[chk])) < tol
            t[g] = np.where(ok, tn, tg)
            rest = g[~ok]
            if rest.size:
                fine, t_fine = _march(shape, o2, d2, speed, tlen, rest, t, eps * 0.04, MAX_STEPS)
                found[rest] = fine[rest]
                t[rest] = t_fine[rest]
        good = found & (t <= tlen * 1.0001)
        sel = idx[good]
        hit[sel] = True
        t_hit[sel] = start[good] + t[good]
        p_hit = o2[good] + t[good, None] * d2[good]
    else:
        p_hit = np.zeros((0, 3), np.float32)

    nu = _normals(shape, p_hit) if len(p_hit) else p_hit
    nw = (nu / cam.scale.astype(np.float32)) @ cam.rot.T.astype(np.float32)
    nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-12)
    view = (-d[hit]).astype(np.float32)
    return Hits(hit, t_hit, p_hit, nu, nw.astype(np.float32), view)


def shade(rgba: np.ndarray, n: np.ndarray, view: np.ndarray, sh: Shading) -> np.ndarray:
    """Lit premultiplied colour (M×4) from looked-up premultiplied colour (M×4)."""
    L = sh.light.astype(np.float32)
    ndl = n @ L
    lam = np.clip(ndl, 0, None)
    out = np.empty_like(rgba)
    out[:, 3] = rgba[:, 3]
    light = np.float32(sh.ambient) + np.float32(sh.diffuse) * lam
    extra = np.zeros(len(n), np.float32)
    if sh.specular > 0:
        hv = view + L
        hv /= np.maximum(np.linalg.norm(hv, axis=1, keepdims=True), 1e-12)
        ndh = np.clip(np.einsum("ij,ij->i", n, hv), 0, 1)
        extra += np.float32(sh.specular) * ndh ** np.float32(sh.shininess) * (ndl > 0)
    if sh.rim > 0:
        ndv = np.clip(np.einsum("ij,ij->i", n, view), 0, 1)
        extra += np.float32(sh.rim) * (1 - ndv) ** 4
    out[:, :3] = rgba[:, :3] * light[:, None] + rgba[:, 3:4] * extra[:, None]
    return out


# --- rendering --------------------------------------------------------------

def _wrap_diff(a: np.ndarray, period: float | None) -> np.ndarray:
    if period:
        a = a - period * np.round(a / period)
    return a


def _footprint(X: np.ndarray, Y: np.ndarray, period: float | None) -> np.ndarray:
    """Per-pixel footprint (source pixels) from a grid of image positions (NaN = miss)."""

    def along(axis):
        dx = _wrap_diff(np.diff(X, axis=axis), period)
        dy = np.diff(Y, axis=axis)
        step = np.hypot(dx, dy)
        pad = [(0, 0), (0, 0)]
        pad[axis] = (1, 0)
        back = np.pad(step, pad, constant_values=np.nan)
        pad[axis] = (0, 1)
        fwd = np.pad(step, pad, constant_values=np.nan)
        return np.fmin(back, fwd)

    with np.errstate(invalid="ignore"):
        fp = np.fmax(along(0), along(1))
    return np.where(np.isfinite(fp), fp, 1.0).astype(np.float32)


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
        fp = _footprint(X, Y, period)
        col = pyr.sample(x, y, fp[hit])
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
