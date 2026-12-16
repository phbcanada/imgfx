"""Gradient Map: colour a scalar (or an image's lightness) through a colour ramp.

The value to map: a scalar as it is (masks, distances, depth, Gradient, Noise), or
for an image its perceptual lightness (OKLab lightness with Ottosson's toe,
`color.toe`, close to CIE L*/100, so mid-grey maps to the middle of the ramp). An
image's alpha is kept: the result is premultiplied by it.

Input range maps that value to the ramp: Low goes to the first colour, High to the
last. Outside the range the ramp is clamped, repeated (a sawtooth: bands that start
again) or mirrored (back and forth), as Gradient's Repeat. Reverse runs the ramp from
the last colour to the first.

The ramp has Stops colours (Colour 1 to Colour N; the rest are ignored), evenly
spaced, interpolated in OKLab by default (perceptually even, and a blend of two
hues doesn't pass through a muddy grey as it can in linear light), or in linear
light, or in sRGB (as most paint programs do). Interpolation smooth (the default)
passes a curve through the stops, a monotone cubic per channel of the blend space
(PCHIP, Fritsch and Carlson): the colour changes without a crease at a stop, where
straight segments (linear) change speed and direction at once and show as light or
dark lines (Mach bands); being monotone, it never overshoots a stop's colour between
stops, so a ramp that only brightens still only brightens. With 2 stops both are the
same. Networks saved before smooth existed load as linear. Bands above 1 posterises the ramp into
that many flat colours, from the first to the last.

Colours are entered sRGB-encoded, as everywhere; the result is linear rgb (rgba for
an rgba input), display-referred in 0–1. The ramp is a lookup table of 4096 entries,
so it is smooth at every bit depth that matters.
"""

import numpy as np
from scipy.interpolate import PchipInterpolator

from imgfx.color import linear_to_srgb, oklab_to_rgb, rgb_to_oklab, srgb_to_linear, toe
from imgfx.filters import unpremultiply

NAME = "Gradient Map"
CATEGORY = "Finishing"
DESCRIPTION = "Colour a scalar, or an image's lightness, through a ramp of up to five colours."
INPUTS = {"value": ["image", "scalar"]}
OUTPUT = ["rgb", "rgba"]
PARAMS = {
    "stops":   {"type": "int", "default": 5, "min": 2, "max": 5},
    "color_1": {"type": "color", "default": [0.04, 0.03, 0.14], "label": "Colour 1"},
    "color_2": {"type": "color", "default": [0.33, 0.08, 0.45], "label": "Colour 2"},
    "color_3": {"type": "color", "default": [0.85, 0.24, 0.3], "label": "Colour 3"},
    "color_4": {"type": "color", "default": [0.99, 0.62, 0.2], "label": "Colour 4"},
    "color_5": {"type": "color", "default": [0.99, 0.97, 0.75], "label": "Colour 5"},
    "space":   {"type": "enum", "default": "oklab", "options": ["oklab", "linear", "srgb"],
                "label": "Blend in"},
    "interpolation": {"type": "enum", "default": "smooth", "options": ["smooth", "linear"]},
    "input_range": {"type": "range", "default": [0.0, 1.0], "min": 0.0, "max": 1.0, "step": 0.01,
                "label": "Input range"},
    "repeat":  {"type": "enum", "default": "clamp", "options": ["clamp", "repeat", "mirror"]},
    "bands":   {"type": "int", "default": 0, "min": 0, "max": 32},
    "reverse": {"type": "bool", "default": False},
}

_LUT = 4096


def ramp(colours, space: str, size: int = _LUT, interpolation: str = "linear") -> np.ndarray:
    """size × 3 linear rgb: `colours` (linear rgb) evenly spaced, blended in `space`, in
    straight segments (linear) or along a monotone cubic through them (smooth)."""
    c = np.asarray(colours, np.float32)
    if space == "oklab":
        c = rgb_to_oklab(c)
    elif space == "srgb":
        c = linear_to_srgb(c.copy())
    t = np.linspace(0, len(c) - 1, size, dtype=np.float32)
    if interpolation == "smooth" and len(c) > 2:
        lut = PchipInterpolator(np.arange(len(c)), c.astype(np.float64), axis=0)(t).astype(np.float32)
    else:
        i = np.minimum(t.astype(np.int64), len(c) - 2)
        f = (t - i)[:, None]
        lut = c[i] * (1 - f) + c[i + 1] * f
    if space == "oklab":
        lut = oklab_to_rgb(lut)
    elif space == "srgb":
        lut = srgb_to_linear(lut)
    return np.clip(lut, 0, 1).astype(np.float32)


def run(value, stops, color_1, color_2, color_3, color_4, color_5, space, interpolation, input_range, repeat,
        bands, reverse, ctx):
    alpha = None
    if value.ndim == 2:
        v = np.asarray(value, np.float32)
    else:
        rgb, alpha = unpremultiply(value)
        v = toe(rgb_to_oklab(np.maximum(rgb, 0))[..., 0])
    low, high = input_range
    t = (v - np.float32(low)) / np.float32(max(high - low, 1e-6))
    if repeat == "repeat":
        t = t % 1.0
    elif repeat == "mirror":
        t = 1.0 - np.abs((t % 2.0) - 1.0)
    else:
        t = np.clip(t, 0.0, 1.0)
    if bands > 1:
        t = np.minimum(np.floor(t * bands), bands - 1) / np.float32(bands - 1)
    if reverse:
        t = 1 - t
    lut = ramp([color_1, color_2, color_3, color_4, color_5][:stops], space, interpolation=interpolation)
    idx = np.clip(np.rint(t * (_LUT - 1)), 0, _LUT - 1).astype(np.int32)
    out = lut[idx]
    if alpha is not None:
        out *= alpha[..., None]
        out = np.concatenate([out, alpha[..., None]], axis=2)
    return np.ascontiguousarray(out, np.float32)
