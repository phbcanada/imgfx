"""Polar Remap: unroll an image around a centre into a strip, or roll a strip into a disc.

"to polar" lays the image out by angle and distance from the centre: angle runs
left to right across the width (counter-clockwise on screen, starting at Rotate°
from the right), distance from 0 at the top to Radius at the bottom. "from polar"
does the reverse, so the two in sequence give back the image within Radius, and
anything done in between happens in polar terms: a vertical Pixel Sort or Smear
becomes radial, a horizontal one circular, vertical stripes become rays and
horizontal stripes rings.

Repeats > 1 fits 360° / Repeats into the width instead of the full circle, so
"from polar" repeats the strip that many times around the centre (a kaleidoscope),
and a "to polar" → "from polar" pair with the same Repeats copies one wedge of the
image all the way round.

Edges says what is fetched from beyond the source: beyond the image for "to
polar", beyond Radius for "from polar" (around the circle the strip always wraps).

The image may also be a field: a mask, labels (the nearest pixel's id) or a vector
field. Vectors says what happens to a field's offsets: they keep their directions
("as they are"), or scale and turn with the remap, so a field pointing outward
becomes one pointing down the strip (see `imgfx.warp.carry_vectors`). Vectors has
no effect on other inputs.

Where the remap shrinks the source (near the centre of "from polar", where a whole
strip row meets in a few pixels; far out in "to polar", where a circle is squeezed
into the width), lookups are averaged over the area each output pixel covers
(`imgfx.warp.Pyramid.sample_aniso`), so thin lines stay continuous instead of
breaking into dots. Labels still take the nearest pixel.

Radius is a fraction of half the canvas diagonal, so at 1 with the centre in the
middle the strip reaches exactly into the corners whatever the canvas's shape.

Resolution: the centre and Radius are fractions of the canvas, so proxy and full
render match.
"""

import numpy as np

from imgfx import warp

NAME = "Polar Remap"
CATEGORY = "Distort"
DESCRIPTION = "Unroll the image around a centre into angle × distance, or roll it back into a disc."
INPUTS = {"image": ["image", "scalar", "vector", "labels"]}
OUTPUT = "same"
PARAMS = {
    "mode":     {"type": "enum", "default": "to polar", "options": ["to polar", "from polar"]},
    "center": {"type": "point", "default": [0.5, 0.5], "min": -2.0, "max": 3.0, "label": "Centre"},
    "radius":   {"type": "float", "default": 1.0, "min": 0.01, "max": 4.0, "step": 0.01},
    "rotate":   {"type": "angle", "default": 0.0, "step": 1.0},
    "repeats":  {"type": "int", "default": 1, "min": 1, "max": 64},
    "edges":    {"type": "enum", "default": "clamp", "options": list(warp.EDGES)},
    "vectors":  {"type": "enum", "default": "as they are", "options": list(warp.VECTORS)},
}


_SHARP = 2 ** 0.5  # lookups whose footprint is at most this read the source directly


def _look(src, x, y, du, dv, edges, vectors):
    """`src` at positions x, y (h×w), filtered over the footprint du, dv (h×w×2) where
    the remap shrinks it; labels take the nearest pixel."""
    if np.issubdtype(src.dtype, np.integer):
        return warp.sample_labels(src, x, y, edges)
    h, w = x.shape
    reach = max(np.hypot(du[..., 0], du[..., 1]).max(), np.hypot(dv[..., 0], dv[..., 1]).max())
    if reach <= _SHARP:
        out = warp.sample(src, x, y, edges)
    else:
        out = warp.Pyramid(src, edges).sample_aniso(x.ravel(), y.ravel(), du.reshape(-1, 2), dv.reshape(-1, 2))
        out = out.reshape(h, w, *src.shape[2:])
    if src.ndim == 3 and src.shape[2] == 2:
        out = warp.carry_vectors(out, du, dv, vectors, x, y, (src.shape[1], src.shape[0]), edges)
    return out


def run(image, mode, center, radius, rotate, repeats, edges, vectors, ctx):
    h, w = image.shape[:2]
    cx, cy = np.float32(center[0] * w), np.float32(center[1] * h)
    r_px = np.float32(radius * np.hypot(w, h) / 2)
    span = np.float32(2 * np.pi / repeats)  # angle covered by the strip's width
    rot = np.float32(np.radians(rotate))
    # Positions of pixel centres, in units where pixel i covers [i, i + 1).
    px = np.arange(w, dtype=np.float32)[None, :] + 0.5
    py = np.arange(h, dtype=np.float32)[:, None] + 0.5
    shape = (h, w)

    if mode == "to polar":
        theta = rot + px / w * span
        r = py / h * r_px
        cos, sin = np.cos(theta), np.sin(theta)
        sx = cx + r * cos
        sy = cy - r * sin  # y points down on screen
        # How far the lookup moves per output pixel right (along the angle) and down
        # (outward), for filtering and for carrying vectors.
        da = r * span / w
        du = np.stack(np.broadcast_arrays(-da * sin, -da * cos), axis=-1)
        dr = r_px / h
        dv = np.stack(np.broadcast_arrays(dr * cos + 0 * r, -dr * sin + 0 * r), axis=-1)
        return _look(image, np.broadcast_to(sx - 0.5, shape), np.broadcast_to(sy - 0.5, shape),
                     du, dv, edges, vectors)

    dx, dy = px - cx, py - cy
    rho = np.maximum(np.hypot(dx, dy), np.float32(1e-3))
    theta = np.arctan2(-dy, dx) - rot
    u = (theta / span) % 1 * w  # column in the strip, wrapping around the circle
    v = rho / r_px * h
    ku, kv = w / span / rho**2, h / r_px / rho
    du = np.stack([dy * ku, dx * kv], axis=-1)
    dv = np.stack([-dx * ku, dy * kv], axis=-1)
    # Pad columns on each side with the opposite edge, so columns wrap (also for the
    # wide footprints near the centre) while rows still follow Edges.
    pad = max(1, w // 4) if not np.issubdtype(image.dtype, np.integer) else 1
    src = np.concatenate([image[:, -pad:], image, image[:, :pad]], axis=1)
    return _look(src, np.broadcast_to(u - 0.5 + pad, shape), np.broadcast_to(v - 0.5, shape),
                 du, dv, edges, vectors)
