"""Fractal Fold: a kaleidoscopic IFS (KIFS): fold, turn and scale space again and again, then look the image up.

Every output pixel's position goes through Iterations rounds of:
  fold    mirror it into one part of the plane, around the Centre:
            mirror x   across the vertical line through the Centre
            mirror xy  across both the vertical and the horizontal line
            wedge      into one half-wedge of Symmetry wedges (a kaleidoscope)
            triangle   across the three sides of a triangle's fan of lines at 90°,
                       210° and 330° (Sierpinski-like)
  turn    by Rotate, counter-clockwise on screen
  scale   by Scale about the Pivot (p → Scale·p − Pivot·(Scale − 1)), so the Pivot,
          if it lies in the folded part, stays where it is
and at the end the scaling is undone about the Pivot (÷ Scaleⁿ), so the image keeps
its size round the Pivot and each round adds folds a factor Scale smaller: nested
mirror images. Image size enlarges or shrinks the image within the folded space.

The folds are mirror reflections, so the result is continuous everywhere: no tears
or seams, only creases where the image meets its mirror image. Iterations 0 gives
the image back (at Image size 1). Edges says what is fetched where a position lands
beyond the image; mirror (the default) keeps the result seamless there too.

Filtering: every step is a reflection, a rotation or a scale that is undone at
the end, so the folds themselves never shrink the image, however many there are.
Image size below 1 does; each pixel's footprint is tracked through the steps and
the lookup then averages that area (`warp.Pyramid.sample_aniso`), so it doesn't
shimmer.

Resolution: the Centre and Pivot are fractions of the canvas and lengths are in
units of half its short side, so proxy and full render match.

The idea of kaleidoscopic IFS comes from Knighty's fractal forum posts and many
Shadertoy shaders; this is an independent implementation.
"""

import numpy as np

from imgfx import warp

NAME = "Fractal Fold"
CATEGORY = "Distort"
DESCRIPTION = "Fold, turn and scale space again and again (a kaleidoscopic IFS): nested mirror images."
INPUTS = {"image": ["image", "scalar"]}
OUTPUT = "same"
PARAMS = {
    "fold":       {"type": "enum", "default": "wedge", "options": ["mirror x", "mirror xy", "wedge", "triangle"]},
    "symmetry":   {"type": "int", "default": 6, "min": 2, "max": 24, "label": "Symmetry (wedge)"},
    "iterations": {"type": "int", "default": 4, "min": 0, "max": 12},
    "scale":      {"type": "float", "default": 1.6, "min": 1.0, "max": 3.0, "step": 0.01},
    "rotate":     {"type": "angle", "default": 0.0, "step": 1.0},
    "center":     {"type": "point", "default": [0.5, 0.5], "label": "Centre"},
    "pivot":      {"type": "point", "default": [0.75, 0.5]},
    "image_size": {"type": "float", "default": 1.0, "min": 0.1, "max": 4.0, "step": 0.01},
    "edges":      {"type": "enum", "default": "mirror", "options": list(warp.EDGES)},
}

_SHARP = 2 ** 0.5  # footprints up to this read the source directly (see warp.Pyramid)
_TRIANGLE = [np.radians(a) for a in (90.0, 210.0, 330.0)]


class _Space:
    """Positions q (x right, y up, in units of half the canvas's short side, around
    the Centre) and their Jacobian J = dq / d(pixel), transformed together."""

    def __init__(self, x, y, j00, j01, j10, j11):
        self.x, self.y = x, y
        self.j = [j00, j01, j10, j11]

    def apply(self, m00, m01, m10, m11):
        """q ← M q and J ← M J, for a 2 × 2 matrix M (scalars or per-pixel arrays)."""
        x, y = self.x, self.y
        self.x, self.y = m00 * x + m01 * y, m10 * x + m11 * y
        a, b, c, d = self.j
        self.j = [m00 * a + m01 * c, m00 * b + m01 * d, m10 * a + m11 * c, m10 * b + m11 * d]

    def mirror(self, nx, ny):
        """Reflect the positions on the negative side of the line through the origin
        with normal (nx, ny) onto the positive side."""
        neg = (self.x * nx + self.y * ny) < 0
        # I - 2 n nᵀ where folded, I elsewhere
        k = np.where(neg, np.float32(2), np.float32(0))
        self.apply(1 - k * nx * nx, -k * nx * ny, -k * nx * ny, 1 - k * ny * ny)

    def wedge(self, n):
        """Fold into the half-wedge 0 ≤ angle ≤ π / n: turn back by whole wedges of
        2π / n, then mirror the far half of the wedge across its middle."""
        span = np.float32(2 * np.pi / n)
        ang = np.arctan2(self.y, self.x)
        turn = -np.floor(ang / span) * span  # rotation bringing the angle into [0, span)
        c, s = np.cos(turn), np.sin(turn)
        self.apply(c, -s, s, c)
        mid = span / 2
        self.mirror(np.sin(mid), -np.cos(mid))  # normal pointing towards angle 0's side


def run(image, fold, symmetry, iterations, scale, rotate, center, pivot, image_size, edges, ctx):
    h, w = image.shape[:2]
    unit = np.float32(min(w, h) / 2)
    cx, cy = np.float32(center[0] * w), np.float32(center[1] * h)
    px = (np.arange(w, dtype=np.float32)[None, :] + 0.5 - cx) / unit
    py = -(np.arange(h, dtype=np.float32)[:, None] + 0.5 - cy) / unit
    x, y = np.broadcast_arrays(px, py)
    one = np.float32(1 / unit)
    zero = np.float32(0)
    sp = _Space(x.astype(np.float32), y.astype(np.float32), one, zero, zero, -one)

    ox = np.float32((pivot[0] * w - cx) / unit)
    oy = np.float32(-(pivot[1] * h - cy) / unit)
    s = np.float32(scale)
    r = np.radians(rotate)
    rc, rs = np.float32(np.cos(r)), np.float32(np.sin(r))
    for _ in range(iterations):
        if fold == "mirror x":
            sp.mirror(1.0, 0.0)
        elif fold == "mirror xy":
            sp.mirror(1.0, 0.0)
            sp.mirror(0.0, 1.0)
        elif fold == "wedge":
            sp.wedge(symmetry)
        else:
            for a in _TRIANGLE:
                sp.mirror(np.float32(np.cos(a)), np.float32(np.sin(a)))
        sp.apply(rc, -rs, rs, rc)
        sp.apply(s, 0, 0, s)
        sp.x, sp.y = sp.x - ox * (s - 1), sp.y - oy * (s - 1)

    # Undo the overall scaling about the pivot, then place the image: q → source pixel.
    back = np.float32(s ** -iterations)
    qx = (sp.x - ox) * back + ox
    qy = (sp.y - oy) * back + oy
    k = unit / np.float32(image_size)
    u = cx + qx * k - 0.5
    v = cy - qy * k - 0.5
    j00, j01, j10, j11 = (np.broadcast_to(np.asarray(j, np.float32), (h, w)) * back * k for j in sp.j)
    du = np.stack([j00.ravel(), -j10.ravel()], axis=-1)  # source movement per output pixel right
    dv = np.stack([j01.ravel(), -j11.ravel()], axis=-1)  # ... and down

    reach = max(np.hypot(*du.T).max(), np.hypot(*dv.T).max())
    if reach <= _SHARP:
        return warp.sample(image, u, v, edges)
    out = warp.Pyramid(image, edges).sample_aniso(u.ravel(), v.ravel(), du, dv)
    return out.reshape(h, w, *image.shape[2:])
