"""Exposure, Contrast, Highlights and Shadows, loosely modelled on Lightroom's Light panel.

Applied in Lightroom's order. Exposure is a plain multiply by 2**stops.
Contrast is a global S-curve in stops around mid grey. Highlights and
Shadows are local: the gain for each pixel depends on the brightness of its
surroundings (an edge-preserving blur of log luminance), not of the pixel
alone, so fine detail and local contrast survive. Every adjustment is a
gain that multiplies RGB, which keeps hue and saturation.

The constants below are the knobs to experiment with: edit, save, Ctrl+R.
"""

import numpy as np
from scipy.ndimage import uniform_filter

NAME = "Lighting"
DESCRIPTION = "Exposure, Contrast, Highlights and Shadows, loosely modelled on Lightroom's Light panel."
INPUTS = ["image"]
OUTPUT = "same"
PARAMS = {
    "exposure":   {"type": "float", "default": 0.0, "min": -5.0, "max": 5.0, "step": 0.01},
    "contrast":   {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "highlights": {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "shadows":    {"type": "int",   "default": 0,   "min": -100, "max": 100},
}

MID_GREY = 0.18          # tones are measured in stops from here
CONTRAST_STRENGTH = 0.6  # slope change at contrast = ±100 (must stay below 1 so the curve never reverses)
CONTRAST_RANGE = 3.0     # stops from mid grey where contrast pushes hardest; it fades beyond
SHADOW_STOPS = 2.0       # gain at shadows = ±100 where the shadow mask is 1
HIGHLIGHT_STOPS = 2.0    # gain at highlights = ±100 where the highlight mask is 1
SHADOW_RANGE = 4.0       # stops below mid grey where the shadow mask reaches 1
HIGHLIGHT_RANGE = 2.5    # stops above mid grey where the highlight mask reaches 1 (≈ white)
RADIUS = 0.01            # neighbourhood radius as a fraction of the long side
EDGE = 0.25              # guided-filter epsilon in stops²: smaller keeps edges sharper


def run(image, exposure, contrast, highlights, shadows, ctx):
    if image.ndim != 3:
        raise ValueError("Lighting needs an rgb or rgba image, not a scalar mask")
    out = image.astype(np.float32, copy=True)  # alpha, if any, is carried over unchanged
    rgb = out[..., :3]
    # Gains multiply premultiplied colour directly: scaling commutes with premultiplying.
    rgb *= np.float32(2.0 ** exposure)
    if contrast == 0 and shadows == 0 and highlights == 0:
        return out

    alpha = out[..., 3] if out.shape[2] == 4 else None
    lum = ctx.luminance(rgb)
    if alpha is not None:
        # Brightness of the colour itself, not dimmed by partial transparency.
        lum = np.divide(lum, alpha, out=np.zeros_like(lum), where=alpha > 0)
    log_lum = np.log2(np.maximum(lum, np.float32(2.0 ** -16)))
    del lum

    if contrast != 0:
        # Per-pixel S-curve in stops: d -> d + s·d / (1 + (d/R)²). Mid grey is
        # fixed, the push peaks R stops out, and the extremes are left alone.
        d = log_lum - np.float32(np.log2(MID_GREY))
        s = np.float32(contrast / 100 * CONTRAST_STRENGTH)
        gain = s * d / (1 + (d / np.float32(CONTRAST_RANGE)) ** 2)
        rgb *= np.exp2(gain)[..., None]
        log_lum += gain  # a uniform gain shifts log luminance by the same amount
        del d, gain
    if shadows == 0 and highlights == 0:
        return out

    radius = max(1, round(RADIUS * max(ctx.width, ctx.height)))
    # Weighting by alpha keeps transparent areas from darkening their neighbours.
    base = _guided_filter(log_lum, radius, EDGE, weight=alpha)
    del log_lum

    stops = base - np.float32(np.log2(MID_GREY))
    shadow_mask = _smoothstep(-stops / SHADOW_RANGE)
    highlight_mask = _smoothstep(stops / HIGHLIGHT_RANGE)
    gain = (shadows / 100 * SHADOW_STOPS) * shadow_mask + (highlights / 100 * HIGHLIGHT_STOPS) * highlight_mask
    rgb *= np.exp2(gain.astype(np.float32))[..., None]
    return out


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _guided_filter(p, radius, eps, weight=None):
    """Self-guided filter (He et al.): an edge-preserving blur built from box filters.

    With `weight`, every box average is a weighted average, so pixels with
    weight 0 (fully transparent) don't contribute.
    """
    size = 2 * radius + 1
    if weight is None:
        def box(x):
            return uniform_filter(x, size, mode="reflect")
    else:
        norm = np.maximum(uniform_filter(weight, size, mode="reflect"), np.float32(1e-6))

        def box(x):
            return uniform_filter(x * weight, size, mode="reflect") / norm
    mean = box(p)
    var = np.maximum(box(p * p) - mean * mean, 0)
    a = var / (var + np.float32(eps))
    b = mean - a * mean
    return box(a) * p + box(b)
