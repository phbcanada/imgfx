"""Fractal Fold: a kaleidoscope nested inside itself (a kaleidoscopic IFS).

The controls come in two groups: Pattern changes the geometry but keeps the same
part of the image in use, and Source picks that part without changing the geometry.

Pattern (the geometry, centred on the canvas):
  Symmetry     how many mirrored wedge pairs go round the centre (2 mirrors left
               to right and top to bottom; 1 a single mirror across the middle)
  Levels       how many kaleidoscopes are nested: 1 is a plain kaleidoscope, each
               further level adds a smaller one inside the last
  Level size   how big each nested level is compared with the one outside it
  Twist        how far each level is turned from the one outside it (the turns
               add up over the levels, so a few degrees go a long way)
  Spacing      how far from the centre the nested levels sit: 0 nests them all
               round the centre (concentric), larger values spread them out along
               the middle of each wedge

Source (which part of the image fills the pattern):
  Source       the point of the image at the heart of the pattern (⌖ Pick it on
               the image: Show source area helps)
  Source zoom  how much the image is magnified: 2 uses a patch half as wide
  Source rotate  turns the patch about Source (counter-clockwise on the image,
               so the image appears turned the other way in the pattern)

Edges says what the pattern shows where it reaches beyond the image: "mirror"
reflects the image (seamless), "clamp" repeats its edge pixels, "wrap" tiles it,
and "transparent" leaves those places empty, so an rgb image becomes rgba (a
scalar becomes 0 there), with anti-aliased borders.

The image may also be a field: a mask, labels (the nearest pixel's id, 0 beyond a
transparent edge) or a vector field (zero beyond a transparent edge). Vectors says
what happens to a field's offsets: kept as they are, so the whole pattern flows
one way, or scaled and turned with the folds, so the flow is mirrored and turned
with the pattern (see `imgfx.warp.carry_vectors`). Vectors has no effect on other
inputs.

Show source area shows the image itself instead, dimmed except for the pixels the
pattern uses, so it is easy to see which part of the image Source and Source zoom
pick out.

How it works: every output position is folded into one half-wedge (mirror
reflections, so the result is continuous: creases but no tears), then turned by
Twist and enlarged by 1 / Level size, both about a pivot Spacing out along the
middle of the wedge, Levels times over. The enlargement is then undone, so the
image keeps its size and each level adds smaller mirror images, and so is one
turn, which keeps the patch of image used from turning with Twist. The pivot is
placed on Source; beyond the image, Edges decides.

Filtering: the folds never shrink the image; Source zoom below 1 does, and each
pixel's footprint is tracked through the steps so that lookup averages the area it
covers (`warp.Pyramid.sample_aniso`).

Resolution: Source is a fraction of the canvas, lengths are in units of half its
short side, so proxy and full render match.

The idea of kaleidoscopic IFS comes from Knighty's fractal forum posts and many
Shadertoy shaders; this is an independent implementation.
"""

import cv2
import numpy as np

from imgfx import warp

NAME = "Fractal Fold"
CATEGORY = "Distort"
DESCRIPTION = "A kaleidoscope nested inside itself: Pattern sets the geometry, Source the part of the image used."
INPUTS = {"image": ["image", "scalar", "vector", "labels"]}
OUTPUT = ["rgb", "rgba", "scalar", "vector", "labels"]  # the input's type; rgb becomes rgba with transparent edges
PARAMS = {
    "symmetry":    {"type": "int", "default": 6, "min": 1, "max": 16},
    "levels":      {"type": "int", "default": 4, "min": 1, "max": 8},
    "level_size":  {"type": "float", "default": 0.6, "min": 0.3, "max": 0.9, "step": 0.01},
    "twist":       {"type": "angle", "default": 0.0, "min": -20.0, "max": 20.0, "step": 0.5},
    "spacing":     {"type": "float", "default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01},
    "source":      {"type": "point", "default": [0.5, 0.5]},
    "source_zoom": {"type": "float", "default": 1.0, "min": 0.25, "max": 4.0, "step": 0.01},
    "source_rotate": {"type": "angle", "default": 0.0, "step": 1.0},
    "edges":       {"type": "enum", "default": "mirror", "options": ["mirror", "clamp", "wrap", "transparent"]},
    "show_source": {"type": "bool", "default": False, "label": "Show source area"},
    "vectors":     {"type": "enum", "default": "as they are", "options": list(warp.VECTORS)},
}

_SHARP = 2 ** 0.5  # footprints up to this read the source directly (see warp.Pyramid)
_DIM = 0.15        # brightness of unused pixels in Show source area


def _fold(x, y, j, n):
    """Fold positions (x, y) into the half-wedge 0 ≤ angle ≤ π / n, and their
    Jacobian rows j = [j00, j01, j10, j11] with them: turn back by whole wedges
    of 2π / n, then mirror the far half of the wedge across its middle."""
    span = np.float32(2 * np.pi / n)
    turn = -np.floor(np.arctan2(y, x) / span) * span
    c, s = np.cos(turn), np.sin(turn)
    x, y = c * x - s * y, s * x + c * y
    j = [c * j[0] - s * j[2], c * j[1] - s * j[3], s * j[0] + c * j[2], s * j[1] + c * j[3]]
    mid = span / 2
    nx, ny = np.float32(np.sin(mid)), np.float32(-np.cos(mid))  # normal towards angle 0's side
    k = np.where(x * nx + y * ny < 0, np.float32(2), np.float32(0))
    m00, m01, m11 = 1 - k * nx * nx, -k * nx * ny, 1 - k * ny * ny
    x, y = m00 * x + m01 * y, m01 * x + m11 * y
    j = [m00 * j[0] + m01 * j[2], m00 * j[1] + m01 * j[3], m01 * j[0] + m11 * j[2], m01 * j[1] + m11 * j[3]]
    return x, y, j


def _reflect(t, n):
    """Positions t (pixel coordinates) mirrored into [0, n - 1], as OpenCV's
    BORDER_REFLECT_101 does."""
    if n == 1:
        return np.zeros_like(t)
    period = 2 * (n - 1)
    t = np.abs(t) % period
    return np.where(t > n - 1, period - t, t)


def run(image, symmetry, levels, level_size, twist, spacing, source, source_zoom, source_rotate, edges, show_source,
        vectors, ctx):
    h, w = image.shape[:2]
    unit = np.float32(min(w, h) / 2)
    # Pattern space: x right, y up, in units of half the short side, around the canvas centre.
    x = np.broadcast_to((np.arange(w, dtype=np.float32)[None, :] + 0.5 - w / 2) / unit, (h, w))
    y = np.broadcast_to(-(np.arange(h, dtype=np.float32)[:, None] + 0.5 - h / 2) / unit, (h, w))
    one, zero = np.float32(1 / unit), np.float32(0)
    j = [one, zero, zero, -one]  # d(pattern position) / d(pixel)

    mid = np.pi / (2 * symmetry)  # the middle of the half-wedge
    ox, oy = np.float32(spacing * np.cos(mid)), np.float32(spacing * np.sin(mid))
    s = np.float32(1 / level_size)
    a = np.radians(twist)
    tc, ts = np.float32(np.cos(a)), np.float32(np.sin(a))
    for _ in range(levels):
        x, y, j = _fold(x, y, j, symmetry)
        x, y = x - ox, y - oy  # turn about the pivot, so Twist doesn't move the source patch
        x, y = tc * x - ts * y + ox, ts * x + tc * y + oy
        j = [tc * j[0] - ts * j[2], tc * j[1] - ts * j[3], ts * j[0] + tc * j[2], ts * j[1] + tc * j[3]]
        x, y = s * (x - ox) + ox, s * (y - oy) + oy
        j = [s * v for v in j]

    # Undo the enlargement and one turn about the pivot (the patch of image used is
    # the last fold's wedge after one turn, so this keeps Twist from turning it),
    # turn by Source rotate, and put the pivot on Source.
    b = np.radians(source_rotate) - a
    bc, bs = np.float32(np.cos(b)), np.float32(np.sin(b))
    x, y = x - ox, y - oy
    x, y = bc * x - bs * y, bs * x + bc * y
    j = [bc * j[0] - bs * j[2], bc * j[1] - bs * j[3], bs * j[0] + bc * j[2], bs * j[1] + bc * j[3]]
    k = np.float32(s ** -levels) * unit / np.float32(source_zoom)
    u = np.float32(source[0] * w) + x * k - 0.5
    v = np.float32(source[1] * h) - y * k - 0.5
    j00, j01, j10, j11 = (np.broadcast_to(np.asarray(c, np.float32), (h, w)) * k for c in j)
    du = np.stack([j00.ravel(), -j10.ravel()], axis=-1)  # source movement per output pixel right
    dv = np.stack([j01.ravel(), -j11.ravel()], axis=-1)  # ... and down

    transparent = edges == "transparent"
    mode = "clamp" if transparent else edges
    labels = np.issubdtype(image.dtype, np.integer)

    if show_source:
        if edges == "mirror":
            cu, cv = _reflect(u, w), _reflect(v, h)
        elif edges == "wrap":
            cu, cv = u % w, v % h
        else:
            cu, cv = u, v
        cols = np.rint(cu).astype(np.int64).clip(0, w - 1)
        rows = np.rint(cv).astype(np.int64).clip(0, h - 1)
        inside = ((u > -0.5) & (u < w - 0.5) & (v > -0.5) & (v < h - 0.5)) if transparent else np.ones((h, w), bool)
        used = np.zeros(h * w, bool)
        used[(rows * w + cols)[inside]] = True
        used = used.reshape(h, w).astype(np.uint8)
        gap = int(np.ceil(1 / source_zoom))  # minified lookups leave gaps this wide
        if gap > 1:
            used = cv2.dilate(used, np.ones((gap + 1, gap + 1), np.uint8))
        if labels:
            return np.where(used > 0, image, 0).astype(np.int32)
        gain = np.where(used > 0, np.float32(1), np.float32(_DIM))
        if image.ndim == 2:
            return image * gain
        out = image * gain[..., None]
        if image.shape[2] == 4:
            out[..., 3] = image[..., 3]  # dim the colour only
        return out

    reach = max(np.hypot(*du.T).max(), np.hypot(*dv.T).max())
    if labels:
        out = warp.sample_labels(image, u, v, mode)
    elif reach <= _SHARP:
        out = warp.sample(image, u, v, mode)
    else:
        out = warp.Pyramid(image, mode).sample_aniso(u.ravel(), v.ravel(), du, dv).reshape(h, w, *image.shape[2:])
    if image.ndim == 3 and image.shape[2] == 2:
        out = warp.carry_vectors(out, du.reshape(h, w, 2), dv.reshape(h, w, 2), vectors, u, v, (w, h), mode)
    if not transparent:
        return out

    # Fraction of each output pixel that lands on the image, from the distance to its
    # edges measured in output pixels (the image spans -0.5 .. n - 0.5).
    def side(t, n, gx, gy):
        inside = np.minimum(t + 0.5, n - 0.5 - t) / np.maximum(np.hypot(gx, gy), 1e-12)
        return np.clip(inside + 0.5, 0, 1)
    cover = (side(u.ravel(), w, du[:, 0], dv[:, 0]) * side(v.ravel(), h, du[:, 1], dv[:, 1]))
    cover = cover.reshape(h, w).astype(np.float32)
    if labels:
        return np.where(cover >= 0.5, out, 0).astype(np.int32)
    if image.ndim == 2:
        return out * cover
    out = out * cover[..., None]
    if image.shape[2] == 3:
        return np.concatenate([out, cover[..., None]], axis=2)  # rgb gains alpha (premultiplied)
    return out
