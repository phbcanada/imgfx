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
    "center": {"type": "point", "default": [0.5, 0.5], "label": "Centre"},
    "radius":   {"type": "float", "default": 1.0, "min": 0.01, "max": 4.0, "step": 0.01},
    "rotate":   {"type": "angle", "default": 0.0, "step": 1.0},
    "repeats":  {"type": "int", "default": 1, "min": 1, "max": 64},
    "edges":    {"type": "enum", "default": "clamp", "options": list(warp.EDGES)},
    "vectors":  {"type": "enum", "default": "as they are", "options": list(warp.VECTORS)},
}


def run(image, mode, center, radius, rotate, repeats, edges, vectors, ctx):
    h, w = image.shape[:2]
    cx, cy = np.float32(center[0] * w), np.float32(center[1] * h)
    r_px = np.float32(radius * np.hypot(w, h) / 2)
    span = np.float32(2 * np.pi / repeats)  # angle covered by the strip's width
    rot = np.float32(np.radians(rotate))
    # Positions of pixel centres, in units where pixel i covers [i, i + 1).
    px = np.arange(w, dtype=np.float32)[None, :] + 0.5
    py = np.arange(h, dtype=np.float32)[:, None] + 0.5

    if mode == "to polar":
        theta = rot + px / w * span
        r = py / h * r_px
        sx = cx + r * np.cos(theta)
        sy = cy - r * np.sin(theta)  # y points down on screen
        return warp.sample_any(image, sx - 0.5, sy - 0.5, edges, vectors)

    dx, dy = px - cx, py - cy
    theta = np.arctan2(-dy, dx) - rot
    u = (theta / span) % 1 * w  # column in the strip, wrapping around the circle
    v = np.hypot(dx, dy) / r_px * h
    # Pad one column on each side with the opposite edge, so columns wrap while
    # rows still follow Edges.
    src = np.concatenate([image[:, -1:], image, image[:, :1]], axis=1)
    return warp.sample_any(src, np.broadcast_to(u + 0.5, (h, w)), np.broadcast_to(v - 0.5, (h, w)), edges, vectors)
