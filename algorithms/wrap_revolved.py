"""Wrap Revolved: the image wrapped onto a lit cylinder, cone, capsule, torus or ring.

The shape is a profile spun round the vertical axis. The profile is a trapezoid
with Bottom radius and Top radius (half widths) and Height, its corners rounded
by Fillet (a fraction of the largest rounding the profile allows):
  equal radii              a cylinder (a disc when flat)
  one radius 0             a cone; any other pair, a frustum
  Fillet 1                 fully round: a capsule, or a sphere when the profile
                           is square
  Ring radius > 0          the profile moves out from the axis that far (to its
                           centre), making rings and washers, with an inner wall;
                           with Fillet 1 and a square profile, a torus
Front-to-back stretches the shape along its depth axis for oval cross-sections.

Mapping:
  around       the image wraps once round the axis (its centre facing the front)
               and runs along the profile by arc length: for a solid shape from
               the middle of the base, out and up the side and across the top,
               so base, side, fillets and top form one strip without seams; for a
               ring from the inner wall down across the bottom, up the outer wall,
               across the top and back. The image's top is at the top on the
               outside. Wrap (°) fits it into less than the full turn.
  side + caps  the side, between the middles of the rounded rims, gets the whole
               image height, and the image is laid flat on each cap (front at
               the bottom of the image on top). Rings use "around".
  front        projected straight through the object from the front, stretched to
               its width and height.
Repeats fit the image that many times across and down (use Edges wrap or mirror).

The result is rgba: the lit shape, transparent around it, with smooth outlines;
put it on a background with Composite. The input's alpha carries over. See
imgfx.raycast for the camera, lighting and resolution independence.

The rounded profile is an inset trapezoid grown by the fillet radius, whose exact
distance is Inigo Quilez's trapezoid distance (MIT) minus that radius; spun round
the axis it stays exact, so sphere tracing never overshoots.
"""

import numpy as np

from imgfx import raycast

NAME = "Wrap Revolved"
CATEGORY = "Distort"
DESCRIPTION = "Wrap the image onto a lit cylinder, cone, capsule, torus or ring."
INPUTS = {"image": "image"}
OUTPUT = "rgba"
PARAMS = {
    "bottom_radius": {"type": "float", "default": 0.6, "min": 0.0, "max": 3.0, "step": 0.01},
    "top_radius":    {"type": "float", "default": 0.6, "min": 0.0, "max": 3.0, "step": 0.01},
    "height":        {"type": "float", "default": 1.4, "min": 0.01, "max": 4.0, "step": 0.01},
    "ring_radius":   {"type": "float", "default": 0.0, "min": 0.0, "max": 3.0, "step": 0.01},
    "fillet":        {"type": "float", "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01},
    "depth_scale":   {"type": "float", "default": 1.0, "min": 0.1, "max": 4.0, "step": 0.01,
                      "label": "Front-to-back (×)"},
    "mapping":       {"type": "enum", "default": "around", "options": ["around", "side + caps", "front"]},
    **raycast.MAPPING_PARAMS,
    **raycast.VIEW_PARAMS,
    **raycast.SHADING_PARAMS,
}

_TABLE = 2048


def sd_trapezoid(x, y, r1, r2, he):
    """Signed distance to the trapezoid with half widths r1 at y = -he and r2 at
    y = he, symmetric about x = 0 (Inigo Quilez, MIT)."""
    x = np.abs(x)
    k1x, k1y = r2, he
    k2x, k2y = r2 - r1, 2 * he
    k2k2 = max(k2x * k2x + k2y * k2y, 1e-12)
    cax = x - np.minimum(x, np.where(y < 0, r1, r2))
    cay = np.abs(y) - he
    f = np.clip(((k1x - x) * k2x + (k1y - y) * k2y) / k2k2, 0, 1)
    cbx = x - k1x + k2x * f
    cby = y - k1y + k2y * f
    s = np.where((cbx < 0) & (cay < 0), -1, 1)
    return s * np.sqrt(np.minimum(cax * cax + cay * cay, cbx * cbx + cby * cby))


def inset(b, t, h, r):
    """The trapezoid (half widths b at y = -h, t at y = h) moved in by r on every
    side: (x0, y0, x1, y1), half widths x0 at y0 and x1 at y1, or None if empty."""
    L = np.hypot(2 * h, t - b)
    k = (t - b) / (2 * h)

    def x_in(y):
        return b + k * (y + h) - r * L / (2 * h)

    y0, y1 = -h + r, h - r
    if k < 0:
        y1 = min(y1, (r * L / (2 * h) - b) / k - h)
    elif k > 0:
        y0 = max(y0, (r * L / (2 * h) - b) / k - h)
    elif x_in(0) < 0:
        return None
    if y1 < y0 - 1e-9:
        return None
    y1 = max(y1, y0)
    return max(x_in(y0), 0.0), y0, max(x_in(y1), 0.0), y1


def max_fillet(b, t, h):
    lo, hi = 0.0, min(h, max(b, t))
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if inset(b, t, h, mid) is not None else (lo, mid)
    return lo


class Revolved:
    def __init__(self, bottom, top, height, ring, fillet):
        h = height / 2
        self.b, self.t, self.h, self.c = bottom, top, h, ring
        self.r = fillet * max_fillet(bottom, top, h)
        x0, y0, x1, y1 = inset(bottom, top, h, self.r)
        self.x0, self.x1 = x0, x1
        self.yc, self.he = (y0 + y1) / 2, (y1 - y0) / 2
        m = max(bottom, top)
        self.half = np.array([ring + m, h, ring + m])

    def profile(self, x, y):
        """Signed distance in the profile plane (x from the profile's centre line)."""
        return sd_trapezoid(x, y - self.yc, self.x0, self.x1, self.he) - self.r

    def sdf(self, pts):
        r = np.hypot(pts[:, 0], pts[:, 2])
        y = pts[:, 1]
        d = self.profile(r - self.c, y)
        if self.c > 0:
            d = np.minimum(d, self.profile(-r - self.c, y))
        return d.astype(np.float32)

    def boundary(self, angles):
        """Profile boundary points in the given directions from (0, yc), by bisection."""
        dx, dy = np.cos(angles), np.sin(angles)
        lo = np.zeros_like(angles)
        hi = np.full_like(angles, 2 * (np.hypot(self.half[0], self.h) + 1))
        for _ in range(48):
            mid = (lo + hi) / 2
            inside = self.profile(mid * dx, self.yc + mid * dy) < 0
            lo = np.where(inside, mid, lo)
            hi = np.where(inside, hi, mid)
        return np.stack([lo * dx, self.yc + lo * dy], -1)


def _mapping(shape: Revolved, kind: str, wrap: float, depth: float):
    turn = 360.0 / wrap
    th = np.linspace(-np.pi, np.pi, _TABLE)
    s_round = raycast.arc_table(np.stack([np.sin(th), depth * np.cos(th)], -1))

    def around_u(x, z):
        return 0.5 + (np.interp(np.arctan2(x, z), th, s_round) - 0.5) * turn

    if kind == "front":
        R, h = shape.half[0], shape.h

        def uv(pt, n):
            return (1 + pt[:, 0] / R) / 2, (h - pt[:, 1]) / (2 * h), None
        return uv

    ring = shape.c > 0
    if ring:
        # A closed loop from the inner wall (angle π), down, out, up and back.
        al = np.linspace(0, 2 * np.pi, _TABLE)
        s_prof = raycast.arc_table(shape.boundary(np.pi + al))

        def prof_s(rp, y):
            return np.interp(np.mod(np.arctan2(y - shape.yc, rp) - np.pi, 2 * np.pi), al, s_prof)
    else:
        ph = np.linspace(-np.pi / 2, np.pi / 2, _TABLE)
        s_prof = raycast.arc_table(shape.boundary(ph))

        def prof_s(rp, y):
            return np.interp(np.arctan2(y - shape.yc, np.abs(rp)), ph, s_prof)

    if kind == "side + caps" and not ring:
        s_a = prof_s(np.array([shape.b]), np.array([-shape.h]))[0]
        s_b = prof_s(np.array([shape.t]), np.array([shape.h]))[0]

        def uv(pt, n):
            x, y, z = pt[:, 0], pt[:, 1], pt[:, 2]
            s = prof_s(np.hypot(x, z), y)
            u = around_u(x, z)
            v = 1 - (s - s_a) / max(s_b - s_a, 1e-9)
            bottom, top = s < s_a, s > s_b
            for m, rad, sign in ((bottom, shape.b, -1), (top, shape.t, 1)):
                rad = max(rad, 1e-6)
                u[m] = 0.5 + x[m] / (2 * rad)
                v[m] = 0.5 + sign * z[m] / (2 * rad)
            return u, v, None  # no single seam period once caps are flat
        return uv

    def uv(pt, n):
        x, y, z = pt[:, 0], pt[:, 1], pt[:, 2]
        s = prof_s(np.hypot(x, z) - shape.c, y)
        return around_u(x, z), 1 - s, turn
    return uv


def run(image, bottom_radius, top_radius, height, ring_radius, fillet, depth_scale, mapping,
        wrap, repeats_u, repeats_v, edges,
        center_x, center_y, size, yaw, pitch, roll, fov,
        light_azimuth, light_elevation, ambient, diffuse, specular, shininess, rim, ctx):
    if max(bottom_radius, top_radius) <= 0:
        return np.zeros((ctx.height, ctx.width, 4), np.float32)
    shape = Revolved(bottom_radius, top_radius, height, ring_radius, fillet)
    cam = raycast.camera(ctx.width, ctx.height, center_x, center_y, size, yaw, pitch, roll, fov,
                         (1.0, 1.0, depth_scale))
    sh = raycast.shading(light_azimuth, light_elevation, ambient, diffuse, specular, shininess, rim)
    return raycast.render(image, shape, cam, _mapping(shape, mapping, wrap, depth_scale), sh,
                          (repeats_u, repeats_v), edges, ctx.width, ctx.height)
