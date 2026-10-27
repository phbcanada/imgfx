"""Seamless Merge: show a second image over the first through a mask, without a visible seam.

A multiband blend (Burt & Adelson 1983): the images are split into frequency bands
(a Laplacian pyramid) and each band is blended through the mask blurred to that
band's own scale. Fine detail switches over sharply at the mask's edge, so it doesn't
ghost as in a feathered blend, while broad differences in colour and light are eased
over a wide band, so there is no hard step. Max blend (spatial) is the widest that
transition gets: the pyramid stops at that scale, and colour from one image doesn't
spread further than that into the other.

The other image is laid over the base with "over" first (its own transparency lets
the base show), and the base is blended towards that, as in Mask Merge. Only the
difference between the two is split into bands, so where the mask is 0 the base is
exact. Both images are fitted to the canvas (Align). Bands can overshoot a little;
values are not clipped except alpha, which is kept in 0..1.

Resolution: a proxy has fewer fine bands than the full render; its bands are the
full render's coarser ones, so the blend looks the same, and the extra full-render
bands only carry detail the proxy can't show.
"""

import cv2
import numpy as np

from imgfx.align import MODES, place

NAME = "Seamless Merge"
CATEGORY = "Merge"
ALIGNS = True  # inputs arrive at their own size; Align fits them
DESCRIPTION = "Show a second image over the first through a mask, blending each level of detail at its own scale."
INPUTS = {"base": "image", "other": "image", "mask": "scalar"}
OUTPUT = "same"
PARAMS = {
    "max_blend": {"type": "float", "default": 200.0, "min": 1.0, "max": 5000.0, "step": 1.0, "spatial": True,
                  "label": "Max blend (px)"},
    "invert":    {"type": "bool", "default": False},
    "align":     {"type": "enum", "default": "fill", "options": list(MODES)},
}


def _down(a):
    return cv2.pyrDown(a, borderType=cv2.BORDER_REFLECT_101)


def _up(a, shape):
    return cv2.pyrUp(a, dstsize=(shape[1], shape[0]), borderType=cv2.BORDER_REFLECT_101)


def _blend_bands(diff, mask, levels):
    """Sum over bands of (band of diff) × (mask at that band's scale), collapsed back
    to full size: the multiband blend of 0 and diff through mask."""
    gauss, masks = [diff], [mask]
    for _ in range(levels):
        if min(gauss[-1].shape[:2]) < 2:
            break
        gauss.append(_down(gauss[-1]))
        masks.append(_down(masks[-1]))
    expand = (lambda m: m[..., None]) if diff.ndim == 3 else (lambda m: m)
    out = gauss[-1] * expand(masks[-1])
    for k in range(len(gauss) - 2, -1, -1):
        shape = gauss[k].shape
        band = gauss[k] - _up(gauss[k + 1], shape)
        out = _up(out, shape) + band * expand(masks[k])
    return out


def run(base, other, mask, max_blend, invert, align, ctx):
    if base.shape[:2] != (ctx.height, ctx.width):
        base = place(base, ctx.width, ctx.height, align)
    other = place(other, ctx.width, ctx.height, align)
    m = np.clip(mask, 0, 1).astype(np.float32)
    if invert:
        m = 1 - m
    # The other image over the base: the base shows through its transparency.
    other_alpha = other[..., 3:4] if other.shape[2] == 4 else np.float32(1)
    target = np.empty(base.shape, np.float32)
    target[..., :3] = other[..., :3] + base[..., :3] * (1 - other_alpha)
    if base.shape[2] == 4:
        target[..., 3:4] = other_alpha + base[..., 3:4] * (1 - other_alpha)
    levels = max(0, int(round(np.log2(max(max_blend, 1.0)))))
    out = base + _blend_bands(np.ascontiguousarray(target - base), m, levels)
    if out.shape[2] == 4:
        np.clip(out[..., 3], 0, 1, out=out[..., 3])
    return out.astype(np.float32)
