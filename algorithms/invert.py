"""Invert: an image's negative.

Two modes:

- **negative**: each channel becomes 1 − value in sRGB-encoded terms, as a paint program
  inverts and as the viewer shows it, so mid-grey (sRGB 0.5) stays mid-grey and colours
  turn to their complements (red to cyan, blue to yellow). Values outside 0–1 are
  clipped first: a scene-referred highlight above white becomes black.
- **lightness**: toe-corrected OKLab lightness Lr (close to CIE L*/100, `color.toe`)
  becomes 1 − Lr, with hue and chroma kept, so light and dark swap but colours stay
  themselves: a navy turns light blue, a pale yellow dark olive. Colours that no longer
  fit the gamut at their new lightness (a light, saturated blue) get Light's soft chroma
  compression at constant lightness and hue (`color.to_rgb_in_gamut`).

Both work on straight (unpremultiplied) colour and keep alpha: transparent areas stay
transparent. The result is display-referred, in 0–1. A scalar input arrives as an opaque
grey image; to invert a mask, use Mask Shape's Invert, which keeps it a scalar.
"""

import numpy as np

from imgfx.color import linear_to_srgb, rgb_to_oklab, srgb_to_linear, to_rgb_in_gamut, toe, toe_inv
from imgfx.filters import unpremultiply

NAME = "Invert"
CATEGORY = "Finishing"
DESCRIPTION = "A negative: every channel inverted as displayed, or lightness alone with the colours kept."
INPUTS = {"image": "image"}
OUTPUT = "same"
PARAMS = {
    "mode": {"type": "enum", "default": "negative", "options": ["negative", "lightness"]},
}


def run(image, mode, ctx):
    rgb, alpha = unpremultiply(image)
    if mode == "negative":
        enc = linear_to_srgb(np.clip(rgb, 0, 1).astype(np.float32))
        out_rgb = srgb_to_linear((1 - enc).astype(np.float32))
    else:
        lab = rgb_to_oklab(np.maximum(rgb, 0).astype(np.float32))
        lab[..., 0] = toe_inv(1 - np.clip(toe(lab[..., 0]), 0, 1))
        out_rgb = np.minimum(to_rgb_in_gamut(lab), 1)  # small negatives kept, as in Light
    out = np.empty_like(image, dtype=np.float32)
    if alpha is None:
        out[...] = out_rgb
    else:
        out[..., :3] = out_rgb * alpha[..., None]
        out[..., 3] = alpha
    return out
