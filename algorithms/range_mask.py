"""Range Mask: select pixels by lightness, saturation and hue (a darktable-style parametric mask).

Colour is measured on unpremultiplied values: lightness is OKLab L (0 black, 1 white,
perceptually even); saturation is Okhsv saturation in percent, the perceptual
counterpart of HSV/HSB saturation (0 grey, 100 on the gamut edge between black and
the hue's purest colour, so a deep navy or a dark red counts as 100; faint tints near
white stay low however bright; colours with negative channels count as 100);
hue is the OKLab hue angle (degrees: about 30 red, 110 yellow, 140 green, 200 cyan,
265 blue, 330 magenta).

Lightness and Saturation are ranges (one slider with two thumbs). Each of the three
gives 1 inside its range and fades to 0 over its Soft margin outside it; the mask is
their product. A Hue width of 360 accepts every hue. Hue means little for nearly grey
pixels, so with a narrower hue range they fade out of the mask as their OKLab chroma
falls below about 0.04. With Greys match any hue they fade in instead, so only the
Saturation range decides whether greys are selected: use it when the hue range should
not cut out the blends along edges between opposite hues (orange against blue sky
passes through grey, leaving a pale outline) or very pale areas (blocky in a JPEG). As in HSV, tinted shadows can be fairly saturated (a little
colour noise is a real share of the little colour there), so combine a Saturation
range with a Lightness range to leave them out. Smooth blurs the mask
(alpha-weighted, a spatial parameter); the result is multiplied by the input's alpha.

Picking: with the panel's eyedropper, a click on the viewer selects colours like the
one clicked (Lightness ± 0.1, Saturation ± 15 %, Hue ± 15°; for a near-grey pixel,
under 8 % saturation, every hue), and a Shift-click widens the ranges just enough to
take in the new colour as well (Hue by the shorter way around the circle). The Soft
settings are left as they are.
"""

import numpy as np

from imgfx.color import okhsv_saturation, rgb_to_oklab
from imgfx.filters import unpremultiply, weighted_gaussian

NAME = "Range Mask"
CATEGORY = "Extract"
DESCRIPTION = "Mask of the pixels within lightness, saturation and hue ranges, softly feathered."
INPUTS = {"image": "image"}
OUTPUT = "scalar"
PARAMS = {
    "lightness":       {"type": "range", "default": [0.0, 1.0], "min": 0.0, "max": 1.0, "step": 0.01},
    "lightness_soft":  {"type": "float", "default": 0.1, "min": 0.0, "max": 0.5, "step": 0.01},
    "saturation":      {"type": "range", "default": [0.0, 100.0], "min": 0.0, "max": 100.0, "step": 1.0,
                        "label": "Saturation (%)"},
    "saturation_soft": {"type": "float", "default": 5.0, "min": 0.0, "max": 50.0, "step": 0.5},
    "hue":             {"type": "angle", "default": 30.0, "min": 0.0, "max": 360.0, "step": 1.0},
    "hue_width":       {"type": "float", "default": 360.0, "min": 0.0, "max": 360.0, "step": 1.0,
                        "label": "Hue width (°)"},
    "hue_soft":        {"type": "float", "default": 20.0, "min": 0.0, "max": 180.0, "step": 1.0,
                        "label": "Hue soft (°)"},
    "greys_any_hue":   {"type": "bool", "default": False, "label": "Greys match any hue"},
    "smooth":          {"type": "float", "default": 0.0, "min": 0.0, "max": 100.0, "step": 0.5, "spatial": True,
                        "label": "Smooth (px)"},
    "invert":          {"type": "bool", "default": False},
}

_PICK_LIGHTNESS = 0.1   # a pick selects the colour's lightness ± this
_PICK_SATURATION = 15.0  # ... its saturation ± this (percent)
_PICK_HUE = 30.0         # ... and a hue band this wide (degrees)
_PICK_GREY = 8.0         # below this saturation (percent) a picked colour has no hue

_GREY_CHROMA = 0.04  # below this chroma, hue fades out of consideration


def _smoothstep(edge0, edge1, x):
    if edge1 <= edge0:
        return (x >= edge0).astype(np.float32)
    t = np.clip((x - edge0) / (edge1 - edge0), 0, 1)
    return t * t * (3 - 2 * t)


def _band(x, lo, hi, soft):
    """1 on [lo, hi], fading to 0 over `soft` outside it."""
    if soft <= 0:  # a hard band, both ends included
        return ((x >= lo) & (x <= hi)).astype(np.float32)
    return _smoothstep(lo - soft, lo, x) * (1 - _smoothstep(hi, hi + soft, x))


def run(image, lightness, lightness_soft, saturation, saturation_soft, hue, hue_width, hue_soft, greys_any_hue,
        smooth, invert, ctx):
    rgb, alpha = unpremultiply(image)
    lab = rgb_to_oklab(np.maximum(rgb, 0))
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    m = _band(lab[..., 0], *lightness, lightness_soft)
    if saturation != (0.0, 100.0):   # the full range accepts everything: skip the work
        m *= _band(okhsv_saturation(lab) * np.float32(100), *saturation, saturation_soft)
    if hue_width < 360:
        h = np.degrees(np.arctan2(lab[..., 2], lab[..., 1]))
        dist = np.abs((h - hue + 180) % 360 - 180)  # 0..180 degrees from the centre hue
        in_hue = 1 - _smoothstep(hue_width / 2, hue_width / 2 + hue_soft, dist)
        coloured = _smoothstep(0, _GREY_CHROMA, chroma)
        # Greys have no hue: they fade out of the mask, or (greys_any_hue) into it.
        m *= 1 - (1 - in_hue) * coloured if greys_any_hue else in_hue * coloured
    if smooth > 0.3:
        m = weighted_gaussian(m, alpha, smooth)
    if invert:
        m = 1 - m
    if alpha is not None:
        m = m * alpha
    return np.asarray(m, np.float32)


def _hue_union(centre_a, width_a, centre_b, width_b):
    """The shortest arc (centre, width) covering two arcs of the hue circle."""
    if width_a >= 360 or width_b >= 360:
        return centre_a, 360.0
    start_a, start_b = centre_a - width_a / 2, centre_b - width_b / 2
    a_then_b = max(width_a, (start_b - start_a) % 360 + width_b)   # from A's start onwards
    b_then_a = max(width_b, (start_a - start_b) % 360 + width_a)
    start, width = (start_a, a_then_b) if a_then_b <= b_then_a else (start_b, b_then_a)
    if width >= 360:
        return centre_a, 360.0
    return round(start + width / 2) % 360, float(np.ceil(width))


def pick(colour, values, extend):
    lab = rgb_to_oklab(np.maximum(np.asarray(colour, np.float32), 0))
    lightness = float(lab[0])
    sat = 100 * float(okhsv_saturation(lab))
    hue = float(np.degrees(np.arctan2(lab[2], lab[1]))) % 360
    # Rounded outwards to the sliders' steps, so the panel shows tidy values.
    light_band = (np.floor((lightness - _PICK_LIGHTNESS) * 100) / 100, np.ceil((lightness + _PICK_LIGHTNESS) * 100) / 100)
    sat_band = (np.floor(sat - _PICK_SATURATION), np.ceil(sat + _PICK_SATURATION))
    hue = round(hue) % 360
    grey = sat < _PICK_GREY
    if not extend:
        out = {"lightness": light_band, "saturation": sat_band}
        return out | ({"hue_width": 360.0} if grey else {"hue": hue, "hue_width": _PICK_HUE})
    lo, hi = values["lightness"]
    out = {"lightness": (min(lo, light_band[0]), max(hi, light_band[1]))}
    lo, hi = values["saturation"]
    out["saturation"] = (min(lo, sat_band[0]), max(hi, sat_band[1]))
    if not grey:
        out["hue"], out["hue_width"] = _hue_union(values["hue"], values["hue_width"], hue, _PICK_HUE)
    return out
