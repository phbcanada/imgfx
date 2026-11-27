"""Segment Field: move each segment by its own random shift, turn and scale (shattered glass).

Every segment of a labels input (Segments, Voronoi) is treated as a rigid piece: it
is turned by a random angle within ±Rotate degrees and scaled by a random factor
within ±Size percent, both about its own centroid, then shifted. The result is the
offset field for Displace (Amount 1): each pixel of a segment shows the content that
the piece's transform brings there, so a piece shows its own content and, near its
edges, a little of its neighbours'. Pixels with label 0 (no segment) don't move.

Direction sets the shifts. Each piece moves a random length up to Shift (a percentage
of the canvas's long side). "random": in a random direction. "outward" and "inward":
away from or towards Center (fractions of the canvas width and height), as in an
explosion or implosion, with Jitter turning each piece's direction by up to that
many degrees; Spread makes pieces further from Center move further (0: distance
doesn't matter; 1: the length is proportional to the distance, the furthest corner
of the canvas getting the full random length).

Random values are drawn from Seed per segment id, so a seed gives the same pieces at
proxy and full resolution (segments made at ANALYSIS_SIZE, or Voronoi's scattered
cells, keep their ids). Centroids scale with the image and shifts are relative, so
the field looks the same at every scale.
"""

import numpy as np

from imgfx.filters import label_geometry

NAME = "Segment Field"
CATEGORY = "Field"
DESCRIPTION = "Offsets that shift, turn and scale each segment as a rigid piece (shattered glass), for Displace."
INPUTS = {"labels": "labels"}
OUTPUT = "vector"
PARAMS = {
    "shift":     {"type": "float", "default": 1.0, "min": 0.0, "max": 50.0, "step": 0.05,
                  "label": "Shift (% of long side)"},
    "direction": {"type": "enum", "default": "random", "options": ["random", "outward", "inward"]},
    "rotate":    {"type": "float", "default": 5.0, "min": 0.0, "max": 180.0, "step": 0.5, "label": "Rotate (°)"},
    "size":      {"type": "float", "default": 0.0, "min": 0.0, "max": 90.0, "step": 0.5, "label": "Size (± %)"},
    "center_x":  {"type": "float", "default": 0.5, "min": -0.5, "max": 1.5, "step": 0.01},
    "center_y":  {"type": "float", "default": 0.5, "min": -0.5, "max": 1.5, "step": 0.01},
    "spread":    {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
    "jitter":    {"type": "float", "default": 20.0, "min": 0.0, "max": 180.0, "step": 1.0, "label": "Jitter (°)"},
    "seed":      {"type": "seed", "default": 1},
}

_ROWS = 512  # rows per chunk, to bound temporary memory at full resolution


def _transforms(n, cx, cy, shift_px, direction, rotate, size, center, spread, jitter, seed, canvas):
    """Per segment id: shift (tx, ty) in pixels, angle in radians, scale factor."""
    rng = np.random.default_rng(seed)
    # Draw every value for every id, in a fixed order, so a piece's values don't
    # depend on which other ids are present.
    u_len, u_dir, u_rot, u_scale = (rng.random(n) for _ in range(4))
    if direction == "random":
        length = shift_px * np.sqrt(u_len)  # uniform over the disc of radius Shift
        theta = 2 * np.pi * u_dir
    else:
        ox, oy = cx - center[0], cy - center[1]
        dist = np.hypot(ox, oy)
        reach = max(np.hypot(max(center[0], canvas[0] - center[0]), max(center[1], canvas[1] - center[1])), 1e-6)
        length = shift_px * u_len * (1 - spread + spread * np.minimum(dist / reach, 1))
        theta = np.arctan2(oy, ox) + np.radians(jitter) * (2 * u_dir - 1)
        if direction == "inward":
            theta = theta + np.pi
    tx, ty = length * np.cos(theta), length * np.sin(theta)
    angle = np.radians(rotate) * (2 * u_rot - 1)
    factor = 1 + size / 100 * (2 * u_scale - 1)
    return tx, ty, angle, factor


def run(labels, shift, direction, rotate, size, center_x, center_y, spread, jitter, seed, ctx):
    h, w = labels.shape
    out = np.zeros((h, w, 2), np.float32)
    if not labels.any():
        return out
    area, cx, cy = label_geometry(labels)
    n = len(area)
    long_side = max(w, h)
    tx, ty, angle, factor = _transforms(n, cx, cy, shift / 100 * long_side, direction, rotate, size,
                                        (center_x * w, center_y * h), spread, jitter, seed, (w, h))
    # A piece moved by p' = c + t + s·R(θ)(p - c) shows at p' the content from p, so
    # pixel q shows the content from c + R(-θ)(q - c - t) / s; the offset is q minus that.
    inv_cos = (np.cos(-angle) / factor).astype(np.float32)
    inv_sin = (np.sin(-angle) / factor).astype(np.float32)
    cx, cy = cx.astype(np.float32), cy.astype(np.float32)
    tx, ty = tx.astype(np.float32), ty.astype(np.float32)
    xs = np.arange(w, dtype=np.float32)[None, :]
    for r0 in range(0, h, _ROWS):
        ids = labels[r0:r0 + _ROWS]
        ys = np.arange(r0, r0 + ids.shape[0], dtype=np.float32)[:, None]
        rx, ry = xs - cx[ids] - tx[ids], ys - cy[ids] - ty[ids]
        c, s = inv_cos[ids], inv_sin[ids]
        sx = cx[ids] + rx * c - ry * s
        sy = cy[ids] + rx * s + ry * c
        none = ids == 0
        out[r0:r0 + ids.shape[0], :, 0] = np.where(none, 0, xs - sx)
        out[r0:r0 + ids.shape[0], :, 1] = np.where(none, 0, ys - sy)
    return out
