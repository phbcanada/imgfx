"""Transform: move, scale and rotate the image, and tilt it in perspective.

The image is treated as a flat card in front of a camera. Scale and Rotate turn
and size it in the picture plane, Pitch and Yaw tip it away from the camera (a
perspective transform), and Position is where its centre lands on the canvas. With
Pitch and Yaw at 0 the transform is an ordinary scale, rotate and translate, and
Field of view has no effect.

Flip horizontal and Flip vertical mirror the image on the card itself, before it is
turned or tilted, so Rotate, Pitch and Yaw act on the flipped card as they would on
the original (Yaw still turns the card's right edge on screen away). Flipped alone,
the image is mirrored exactly, without resampling.

Pitch tips the top edge away from the camera (positive) or the bottom edge
(negative); Yaw turns the right edge away (positive) or the left edge (negative).
Field of view is the camera's angle across the canvas's long side: wide angles
exaggerate the perspective, narrow ones flatten it.

Edges says what lies beyond the image. "transparent" leaves it empty, so an rgb
image becomes rgba (scalars become 0 there), with anti-aliased borders; the others
repeat the image's edge pixels, mirror it or tile it. Where a tilted card's plane
passes behind the camera (beyond the horizon) the result is always empty.

The image may also be a field: a mask, labels (the nearest pixel's id, 0 beyond a
transparent edge) or a vector field (zero beyond a transparent edge). Vectors says
what happens to a field's offsets: kept as they are, or scaled and turned with the
transform, so a rotated field points the rotated way (see
`imgfx.warp.carry_vectors`). Vectors has no effect on other inputs.

Filtering: each output pixel averages the area of the source it covers (a mip
pyramid with anisotropic lookups, `warp.Pyramid.sample_aniso`), so shrinking and
steep perspective don't shimmer or alias.

Resolution: Position is a fraction of the canvas and everything else is relative
or an angle, so proxy and full render match.
"""

import numpy as np

from imgfx import warp

NAME = "Transform"
CATEGORY = "Distort"
DESCRIPTION = "Scale, rotate and move the image, and tilt it in perspective."
INPUTS = {"image": ["image", "scalar", "vector", "labels"]}
OUTPUT = ["rgb", "rgba", "scalar", "vector", "labels"]
PARAMS = {
    "position": {"type": "point", "default": [0.5, 0.5]},
    "scale":    {"type": "float", "default": 1.0, "min": 0.05, "max": 2.0, "step": 0.01},
    "rotate":   {"type": "angle", "default": 0.0, "step": 1.0},
    "pitch":    {"type": "angle", "default": 0.0, "min": -85.0, "max": 85.0, "step": 1.0},
    "yaw":      {"type": "angle", "default": 0.0, "min": -85.0, "max": 85.0, "step": 1.0},
    "fov":      {"type": "float", "default": 50.0, "min": 5.0, "max": 150.0, "step": 1.0,
                 "label": "Field of view"},
    "flip_h":   {"type": "bool", "default": False, "label": "Flip horizontal"},
    "flip_v":   {"type": "bool", "default": False, "label": "Flip vertical"},
    "edges":    {"type": "enum", "default": "transparent", "options": ["transparent", *warp.EDGES]},
    "vectors":  {"type": "enum", "default": "as they are", "options": list(warp.VECTORS)},
}

_SHARP = 2 ** 0.5  # footprints up to this read the source directly (see warp.Pyramid)


def homography(w, h, position, scale, rotate, pitch, yaw, fov, flip_h=False, flip_v=False):
    """3×3 matrix taking source positions (u, v, 1) to output positions, both in
    continuous pixel coordinates (pixel i covers [i, i + 1)), x right, y down."""
    f = (max(w, h) / 2) / np.tan(np.radians(fov) / 2)
    r, p, q = np.radians([rotate, pitch, yaw])
    # Rotations in camera space: x right, y down, z away from the camera.
    roll = np.array([[np.cos(r), np.sin(r), 0], [-np.sin(r), np.cos(r), 0], [0, 0, 1]])  # counter-clockwise on screen
    tip = np.array([[1, 0, 0], [0, np.cos(p), np.sin(p)], [0, -np.sin(p), np.cos(p)]])     # top edge away (-y → +z)
    turn = np.array([[np.cos(q), 0, -np.sin(q)], [0, 1, 0], [np.sin(q), 0, np.cos(q)]])   # right edge away (+x → +z)
    rot = tip @ turn @ roll
    sx = -scale if flip_h else scale  # a flip mirrors the card about its centre
    sy = -scale if flip_v else scale
    centre = np.array([[sx, 0, -sx * w / 2], [0, sy, -sy * h / 2], [0, 0, 1]])
    card = np.column_stack([rot[:, 0], rot[:, 1], [0, 0, f]])  # (a, b, 1) → point on the card, f in front
    camera = np.array([[f, 0, position[0] * w], [0, f, position[1] * h], [0, 0, 1]])
    return camera @ card @ centre


def run(image, position, scale, rotate, pitch, yaw, fov, flip_h, flip_v, edges, vectors, ctx):
    h, w = image.shape[:2]
    inv = np.linalg.inv(homography(w, h, position, scale, rotate, pitch, yaw, fov, flip_h, flip_v)).astype(np.float32)
    x = np.arange(w, dtype=np.float32)[None, :] + 0.5
    y = np.arange(h, dtype=np.float32)[:, None] + 0.5
    nu = inv[0, 0] * x + inv[0, 1] * y + inv[0, 2]
    nv = inv[1, 0] * x + inv[1, 1] * y + inv[1, 2]
    nw = inv[2, 0] * x + inv[2, 1] * y + inv[2, 2]
    front = nw > 1e-6  # the card is in front of the camera here
    nw = np.where(front, nw, np.float32(1))
    u, v = nu / nw, nv / nw
    # How far the source position moves per output pixel right (du) and down (dv).
    w2 = nw * nw
    du = np.stack([(inv[0, 0] * nw - nu * inv[2, 0]) / w2, (inv[1, 0] * nw - nv * inv[2, 0]) / w2], axis=-1)
    dv = np.stack([(inv[0, 1] * nw - nu * inv[2, 1]) / w2, (inv[1, 1] * nw - nv * inv[2, 1]) / w2], axis=-1)

    transparent = edges == "transparent"
    mode = "clamp" if transparent else edges
    if transparent:
        # Fraction of each output pixel the card covers, from the distance to its
        # edges measured in output pixels.
        def side(t, n, gx, gy):
            inside = np.minimum(t, n - t) / np.maximum(np.hypot(gx, gy), 1e-12)
            return np.clip(inside + 0.5, 0, 1)
        cover = side(u, w, du[..., 0], dv[..., 0]) * side(v, h, du[..., 1], dv[..., 1])
        cover = np.where(front, cover, 0).astype(np.float32)
        live = cover > 0
    else:
        cover = front.astype(np.float32)
        live = front

    if np.issubdtype(image.dtype, np.integer):  # labels: the nearest pixel's id, 0 where uncovered
        ids = warp.sample_labels(image, u - 0.5, v - 0.5, mode)
        return np.where(cover >= 0.5, ids, 0).astype(np.int32)

    out = np.zeros((h, w, *image.shape[2:]), np.float32)
    sel = np.flatnonzero(live)
    if sel.size:
        jac_u, jac_v = du.reshape(-1, 2)[sel], dv.reshape(-1, 2)[sel]
        reach = np.maximum(np.hypot(*jac_u.T), np.hypot(*jac_v.T))
        if reach.max() <= _SHARP:  # nowhere shrinks: plain bilinear lookups on the whole grid
            out = warp.sample(image, u - 0.5, v - 0.5, mode)
            out[~live] = 0
        else:
            su, sv = u.ravel()[sel] - 0.5, v.ravel()[sel] - 0.5
            vals = warp.Pyramid(image, mode).sample_aniso(su, sv, jac_u, jac_v)
            out.reshape(-1, *image.shape[2:])[sel] = vals
    if image.ndim == 3 and image.shape[2] == 2:
        out = warp.carry_vectors(out, du, dv, vectors, u - 0.5, v - 0.5, (w, h), mode)

    out *= cover if image.ndim == 2 else cover[..., None]
    if transparent and image.ndim == 3 and image.shape[2] == 3:
        return np.concatenate([out, cover[..., None]], axis=2)  # rgb gains alpha (premultiplied)
    return out
