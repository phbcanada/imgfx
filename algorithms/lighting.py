"""Exposure, Shadows and Highlights, loosely modelled on Lightroom's Light panel.

Exposure is a plain multiply by 2**stops. Shadows and Highlights are local:
the gain for each pixel depends on the brightness of its surroundings (an
edge-preserving blur of log luminance), not of the pixel alone, so fine
detail and local contrast survive. Gains multiply RGB, which keeps hue and
saturation.

The constants below are the knobs to experiment with: edit, save, Ctrl+R.
"""

import numpy as np
from scipy.ndimage import uniform_filter

NAME = "Lighting"
DESCRIPTION = "Exposure, Shadows and Highlights, loosely modelled on Lightroom's Light panel."
INPUTS = ["image"]
OUTPUT = "rgb"
PARAMS = {
    "exposure":   {"type": "float", "default": 0.0, "min": -5.0, "max": 5.0, "step": 0.01},
    "shadows":    {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "highlights": {"type": "int",   "default": 0,   "min": -100, "max": 100},
}

MID_GREY = 0.18          # tones are measured in stops from here
SHADOW_STOPS = 2.0       # gain at shadows = ±100 where the shadow mask is 1
HIGHLIGHT_STOPS = 2.0    # gain at highlights = ±100 where the highlight mask is 1
SHADOW_RANGE = 4.0       # stops below mid grey where the shadow mask reaches 1
HIGHLIGHT_RANGE = 2.5    # stops above mid grey where the highlight mask reaches 1 (≈ white)
RADIUS = 0.01            # neighbourhood radius as a fraction of the long side
EDGE = 0.25              # guided-filter epsilon in stops²: smaller keeps edges sharper


def run(image, exposure, shadows, highlights, ctx):
    # Alpha, if any, is dropped (premultiplied colour is kept as is).
    rgb = image[..., :3] * np.float32(2.0 ** exposure)
    if shadows == 0 and highlights == 0:
        return rgb

    log_lum = np.log2(np.maximum(ctx.luminance(rgb), np.float32(2.0 ** -16)))
    radius = max(1, round(RADIUS * max(ctx.width, ctx.height)))
    base = _guided_filter(log_lum, radius, EDGE)
    del log_lum

    stops = base - np.float32(np.log2(MID_GREY))
    shadow_mask = _smoothstep(-stops / SHADOW_RANGE)
    highlight_mask = _smoothstep(stops / HIGHLIGHT_RANGE)
    gain = (shadows / 100 * SHADOW_STOPS) * shadow_mask + (highlights / 100 * HIGHLIGHT_STOPS) * highlight_mask
    rgb *= np.exp2(gain.astype(np.float32))[..., None]
    return rgb


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _guided_filter(p, radius, eps):
    """Self-guided filter (He et al.): an edge-preserving blur built from box filters."""
    size = 2 * radius + 1
    mean = uniform_filter(p, size, mode="reflect")
    var = uniform_filter(p * p, size, mode="reflect") - mean * mean
    a = var / (var + np.float32(eps))
    b = mean - a * mean
    return uniform_filter(a, size, mode="reflect") * p + uniform_filter(b, size, mode="reflect")
