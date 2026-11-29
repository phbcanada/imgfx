"""Wrap Solid: the image wrapped onto a sphere, ellipsoid, rounded box or pillow, lit.

The shape is a superellipsoid (Barr's superquadric) with radii X, Y (vertical) and Z
(front to back) and two squareness settings:
  Squareness around    the cross-section seen from above: 0 a circle or ellipse,
                       1 a square
  Squareness vertical  the side profile: 0 round, 1 flat top and bottom
So 0 and 0 is a sphere or ellipsoid, 0 around and 1 vertical a cylinder with
rounded rims, 1 and 1 a box, 1 around and 0 vertical a square pillow. Edges are
always smooth; at 1 they are rounded by about 0.7 % of the radius, so highlights
stay crisp. Squareness is spread evenly by feel: the exponent is 2 × 50^squareness.

Mapping:
  around  the image wraps once round the vertical axis (its centre facing the
          front) and from the bottom to the top, both evenly by arc length, so on
          a box each side gets a quarter of the width and the top and bottom
          their share of the height. Wrap (°) fits the image into less than the
          full turn; outside it Edges applies.
  faces   the whole image on each face, upright on the sides, front at the bottom
          on the top face (dice, boxes). Seams between faces are sharp.
  front   projected straight through the object from the front, stretched to its
          X and Y radii (it shows mirrored on the back).
  top     projected straight down through the object from the top, stretched to
          its X and Z radii, its top towards the back (cushions, coins, lids: a
          flat shape with Pitch near 90 faces the viewer with the image upright).
Repeats fit the image that many times across and down (use Edges wrap or mirror).

The result is rgba: the lit shape, transparent around it, with smooth outlines;
put it on a background with Composite. The input's alpha carries over. Light colour
tints the diffuse, specular and rim light, Ambient colour the ambient light. See
imgfx.raycast for the camera, lighting and resolution independence.
"""

import numpy as np

from imgfx import raycast

NAME = "Wrap Solid"
CATEGORY = "Distort"
DESCRIPTION = "Wrap the image onto a lit sphere, ellipsoid, rounded box or pillow."
INPUTS = {"image": "image"}
OUTPUT = "rgba"
PARAMS = {
    "radius_x":        {"type": "float", "default": 1.0, "min": 0.05, "max": 4.0, "step": 0.01, "label": "Radius X"},
    "radius_y":        {"type": "float", "default": 1.0, "min": 0.05, "max": 4.0, "step": 0.01, "label": "Radius Y (vertical)"},
    "radius_z":        {"type": "float", "default": 1.0, "min": 0.05, "max": 4.0, "step": 0.01, "label": "Radius Z (depth)"},
    "square_around":   {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "label": "Squareness around"},
    "square_vertical": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "label": "Squareness vertical"},
    "mapping":         {"type": "enum", "default": "around", "options": ["around", "faces", "front", "top"]},
    **raycast.MAPPING_PARAMS,
    **raycast.VIEW_PARAMS,
    **raycast.SHADING_PARAMS,
}

_TABLE = 2048


def exponent(squareness: float) -> float:
    return float(2 * 50 ** np.clip(squareness, 0, 1))


class Superquadric:
    """Unit superellipsoid: N(x, y, z) = pnorm_q(pnorm_p(x, z), y) = 1. N is a norm no
    larger than the Euclidean one for p, q ≥ 2, so N - 1 never overestimates the
    distance to the surface."""

    kind = raycast.SUPERQUADRIC
    half = np.ones(3)

    def __init__(self, p: float, q: float):
        self.p, self.q = p, q
        self.params = np.array([p, q], np.float64)


def _mapping(shape: Superquadric, radii, kind: str, wrap: float):
    p, q = shape.p, shape.q
    rx, ry, rz = radii
    turn = 360.0 / wrap

    if kind == "around":
        # Around: angle in the (x, z) plane → arc length of the cross-section, scaled by its radii.
        th = np.linspace(-np.pi, np.pi, _TABLE)
        sx, cz = np.sin(th), np.cos(th)
        nrm = raycast.pnorm(sx, cz, p)
        s_round = raycast.arc_table(np.stack([rx * sx / nrm, rz * cz / nrm], -1))
        # Vertical: angle in the (radius, y) plane → arc length from the bottom to the top.
        ph = np.linspace(-np.pi / 2, np.pi / 2, _TABLE)
        cr, sy = np.cos(ph), np.sin(ph)
        nrm = raycast.pnorm(cr, sy, q)
        s_up = raycast.arc_table(np.stack([(rx + rz) / 2 * cr / nrm, ry * sy / nrm], -1))

        def uv(pt, n):
            x, y, z = pt[:, 0], pt[:, 1], pt[:, 2]
            u = 0.5 + (np.interp(np.arctan2(x, z), th, s_round) - 0.5) * turn
            rh = raycast.pnorm(x, z, p)
            v = 1 - np.interp(np.arctan2(y, rh), ph, s_up)
            return u, v, turn
        return uv

    if kind == "faces":
        def uv(pt, n):
            x, y, z = pt[:, 0], pt[:, 1], pt[:, 2]
            ax = np.argmax(np.abs(n), axis=1)
            sgn = np.sign(n[np.arange(len(n)), ax])
            u = np.empty_like(x)
            v = np.empty_like(x)
            # Front/back (z), right/left (x): upright, read correctly from outside.
            m = ax == 2
            u[m] = (1 + sgn[m] * x[m]) / 2
            v[m] = (1 - y[m]) / 2
            m = ax == 0
            u[m] = (1 - sgn[m] * z[m]) / 2
            v[m] = (1 - y[m]) / 2
            # Top: front at the bottom; bottom: front at the top.
            m = ax == 1
            u[m] = (1 + x[m]) / 2
            v[m] = (1 + sgn[m] * z[m]) / 2
            return np.clip(u, 0, 1), np.clip(v, 0, 1), None
        return uv

    if kind == "top":
        def uv(pt, n):
            return (1 + pt[:, 0]) / 2, (1 + pt[:, 2]) / 2, None
        return uv

    def uv(pt, n):
        return (1 + pt[:, 0]) / 2, (1 - pt[:, 1]) / 2, None
    return uv


def run(image, radius_x, radius_y, radius_z, square_around, square_vertical, mapping,
        wrap, repeats_u, repeats_v, edges,
        center_x, center_y, size, yaw, pitch, roll, fov,
        light_azimuth, light_elevation, light_color, ambient, ambient_color, diffuse, specular, shininess,
        rim, ctx):
    shape = Superquadric(exponent(square_around), exponent(square_vertical))
    radii = (radius_x, radius_y, radius_z)
    cam = raycast.camera(ctx.width, ctx.height, center_x, center_y, size, yaw, pitch, roll, fov, radii)
    sh = raycast.shading(light_azimuth, light_elevation, ambient, diffuse, specular, shininess, rim,
                         light_color, ambient_color)
    return raycast.render(image, shape, cam, _mapping(shape, radii, mapping, wrap), sh,
                          (repeats_u, repeats_v), edges, ctx.width, ctx.height)
