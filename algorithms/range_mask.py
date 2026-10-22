"""Range Mask: select pixels by lightness, chroma and hue (a darktable-style parametric mask).

Colour is measured in OKLab on unpremultiplied values: lightness L (0 black, 1 white,
perceptually even), chroma C (0 grey, about 0.3 for the most saturated sRGB colours)
and hue h (degrees: about 30 red, 110 yellow, 140 green, 200 cyan, 265 blue, 330 magenta).

Each of the three gives 1 inside its range and fades to 0 over its Soft margin outside
it; the mask is their product. A Hue width of 360 accepts every hue. Hue means little
for nearly grey pixels, so with a narrower hue range they fade out of the mask as their
chroma falls below about 0.04. Smooth blurs the mask (alpha-weighted, a spatial
parameter); the result is multiplied by the input's alpha.
"""

import numpy as np

from imgfx.color import rgb_to_oklab
from imgfx.filters import unpremultiply, weighted_gaussian

NAME = "Range Mask"
CATEGORY = "Extract"
DESCRIPTION = "Mask of the pixels within lightness, chroma and hue ranges (OKLab), softly feathered."
INPUTS = {"image": "image"}
OUTPUT = "scalar"
PARAMS = {
    "lightness_min":  {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01},
    "lightness_max":  {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
    "lightness_soft": {"type": "float", "default": 0.1, "min": 0.0, "max": 0.5, "step": 0.01},
    "chroma_min":     {"type": "float", "default": 0.0, "min": 0.0, "max": 0.4, "step": 0.005},
    "chroma_max":     {"type": "float", "default": 0.4, "min": 0.0, "max": 0.4, "step": 0.005},
    "chroma_soft":    {"type": "float", "default": 0.02, "min": 0.0, "max": 0.2, "step": 0.005},
    "hue":            {"type": "float", "default": 30.0, "min": 0.0, "max": 360.0, "step": 1.0, "label": "Hue (°)"},
    "hue_width":      {"type": "float", "default": 360.0, "min": 0.0, "max": 360.0, "step": 1.0,
                       "label": "Hue width (°)"},
    "hue_soft":       {"type": "float", "default": 20.0, "min": 0.0, "max": 180.0, "step": 1.0,
                       "label": "Hue soft (°)"},
    "smooth":         {"type": "float", "default": 0.0, "min": 0.0, "max": 100.0, "step": 0.5, "spatial": True,
                       "label": "Smooth (px)"},
    "invert":         {"type": "bool", "default": False},
}

_GREY_CHROMA = 0.04  # below this chroma, hue fades out of consideration


def _smoothstep(edge0, edge1, x):
    if edge1 <= edge0:
        return (x >= edge0).astype(np.float32)
    t = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
    return t * t * (3 - 2 * t)


def _band(x, lo, hi, soft):
    """1 on [lo, hi], fading to 0 over `soft` outside it."""
    return _smoothstep(lo - soft, lo, x) * (1 - _smoothstep(hi, hi + soft, x))


def run(image, lightness_min, lightness_max, lightness_soft, chroma_min, chroma_max, chroma_soft,
        hue, hue_width, hue_soft, smooth, invert, ctx):
    rgb, alpha = unpremultiply(image)
    lab = rgb_to_oklab(np.maximum(rgb, 0))
    lightness = lab[..., 0]
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    m = _band(lightness, lightness_min, lightness_max, lightness_soft)
    m *= _band(chroma, chroma_min, chroma_max, chroma_soft)
    if hue_width < 360:
        h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
        dist = np.abs((h - hue + 180) % 360 - 180)  # 0..180 degrees from the centre hue
        m *= 1 - _smoothstep(hue_width / 2, hue_width / 2 + hue_soft, dist)
        m *= _smoothstep(0, _GREY_CHROMA, chroma)
    if smooth > 0.3:
        m = weighted_gaussian(m, alpha, smooth)
    if invert:
        m = 1 - m
    if alpha is not None:
        m = m * alpha
    return np.asarray(m, np.float32)
