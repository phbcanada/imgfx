"""Exposure, Contrast, Highlights, Shadows, Whites and Blacks, Lightroom-style.

Adapted from LightCraft (https://github.com/storytold/lightcraft, MIT OR Apache-2.0),
crates/pipeline/src/{finish,local,tone}.rs, an open-source Lightroom replacement tuned
against Lightroom's renders. Two stages:

1. Scene-linear, in stops from mid grey (0.18):
   - Exposure multiplies by 2**stops.
   - Highlights and Shadows are local: a gain in stops driven by an edge-aware base
     layer of log luminance (a fast guided filter of a small median), so the adjustment
     follows regions and fine detail keeps its contrast.
2. Tone map, scene light -> display light (0..1), on luminance; colour follows as a ratio:
   - "scene" (raw files): Contrast scales stops about grey, an extended Reinhard
     shoulder rolls highlights into a white point that Whites moves, Blacks bends the toe.
   - "display" (rendered files such as JPEG): identity at neutral settings, with
     Contrast/Whites/Blacks as gamma-2.2 curves anchored at black, grey and white.

The output is display-referred: values are in 0..1. Alpha is carried through unchanged.
The constants below are the knobs to experiment with: edit, save, Ctrl+R.
"""

import numpy as np
from scipy.ndimage import affine_transform, median_filter, uniform_filter

NAME = "Lighting"
DESCRIPTION = "Lightroom-style Light panel: exposure, contrast, highlights, shadows, whites, blacks, with a filmic tone map."
INPUTS = ["image"]
OUTPUT = "same"
PARAMS = {
    "exposure":   {"type": "float", "default": 0.0, "min": -5.0, "max": 5.0, "step": 0.01},
    "contrast":   {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "highlights": {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "shadows":    {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "whites":     {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "blacks":     {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "tone_map":   {"type": "enum",  "default": "scene", "options": ["scene", "display"]},
}

GREY = 0.18

# Highlights / Shadows (stage 1)
HS_STOPS = 1.7              # gain in stops at ±100 where a mask is 1
SHADOW_MASK = (-4.8, 0.3)   # stops from grey: shadow mask is 1 below the first, 0 above the second
SHADOW_POWER = 1.5          # shapes the shadow mask's fall-off
HIGHLIGHT_MASK = (-1.0, 2.8)  # stops from grey: highlight mask rises from 0 to 1 across this range
BASE_RADIUS = 0.015         # guided-filter radius of the base layer, fraction of the long side
BASE_EPS = 0.35             # guided-filter epsilon in stops²: edges of more than ~0.6 stop are kept
BASE_GRID = 1000            # long side (px) of the grid the base is computed on, at any image size;
                            # a 3×3 median there (≈0.15 % of the long side) makes finer lines detail

# Scene tone map (stage 2)
CONTRAST_UP = 0.55          # slope gain at contrast = +100
CONTRAST_DOWN = 0.4         # slope loss at contrast = -100
WHITE_EV = 2.9              # stops above grey that reach display white
WHITES_EV = 1.6             # how far Whites = ±100 moves the white point, in stops
BLACKS_CRUSH = 0.035        # display level crushed to black at blacks = -100
BLACKS_LIFT = 0.03          # display level black is lifted to at blacks = +100

# Tone map lookup table, indexed by stops from grey
LUT_MIN_EV, LUT_MAX_EV, LUT_N = -14.0, 10.0, 4096


def run(image, exposure, contrast, highlights, shadows, whites, blacks, tone_map, ctx):
    if image.ndim != 3:
        raise ValueError("Lighting needs an rgb or rgba image, not a scalar mask")
    out = image.astype(np.float32, copy=True)
    rgb = out[..., :3]
    alpha = out[..., 3] if out.shape[2] == 4 else None
    # Gains multiply premultiplied colour directly: scaling commutes with premultiplying.
    rgb *= np.float32(2.0 ** exposure)

    if highlights or shadows:
        ev = _stops(_straight_luminance(rgb, alpha, ctx))
        base = _tone_base(ev, alpha, ctx)
        del ev
        ws = (1 - _smoothstep(*SHADOW_MASK, base)) ** SHADOW_POWER
        wh = _smoothstep(*HIGHLIGHT_MASK, base)
        delta = np.float32(shadows / 100 * HS_STOPS) * ws + np.float32(highlights / 100 * HS_STOPS) * wh
        del base, ws, wh
        rgb *= np.exp2(delta)[..., None]
        del delta

    lut = _scene_lut(contrast, whites, blacks) if tone_map == "scene" else _display_lut(contrast, whites, blacks)
    _apply_tone_map(rgb, alpha, lut, ctx)
    return out


# --- stage 1: local highlights / shadows ---------------------------------------

def _straight_luminance(rgb, alpha, ctx):
    """Luminance of the colour itself, not dimmed by partial transparency."""
    lum = ctx.luminance(rgb)
    if alpha is not None:
        lum = np.divide(lum, alpha, out=np.zeros_like(lum), where=alpha > 0)
    return lum


def _stops(lum):
    """Stops from mid grey."""
    return np.log2(np.maximum(lum, np.float32(1e-7)) / np.float32(GREY))


def _tone_base(ev, alpha, ctx):
    """Edge-aware base layer of log luminance `ev` (a fast guided filter).

    The filter's coefficients are computed on a grid of about BASE_GRID px (block
    means, then a 3×3 median so thin lines count as detail), upsampled, and applied
    to the full-resolution `ev`, so region edges stay sharp. The grid is the same for
    a proxy and the full render, so both get the same base.
    """
    step = max(1, round(max(ctx.width, ctx.height) / BASE_GRID))
    small, weight = _block_mean(ev, alpha, step)
    if weight is not None:
        # Fill transparent cells from opaque neighbours so the median doesn't pull them in.
        norm = uniform_filter(weight, 3)
        fill = np.divide(uniform_filter(small * weight, 3), norm, out=np.zeros_like(small), where=norm > 1e-6)
        small = np.where(weight > 0, small, fill)
    small = median_filter(small, size=3, mode="reflect")
    radius = max(1, round(BASE_RADIUS * max(small.shape)))
    a, b = _guided_coeffs(small, radius, BASE_EPS, weight)
    return _upsample(a, step, ev.shape) * ev + _upsample(b, step, ev.shape)


def _block_mean(x, weight, step):
    """Mean of each step×step block (alpha-weighted if `weight`), padding edges by repetition."""
    if step == 1:
        return x, weight
    h, w = x.shape
    ph, pw = -h % step, -w % step

    def blocks(a):
        a = np.pad(a, ((0, ph), (0, pw)), mode="edge")
        return a.reshape(a.shape[0] // step, step, a.shape[1] // step, step).mean(axis=(1, 3), dtype=np.float32)

    if weight is None:
        return blocks(x), None
    wm = blocks(weight)
    return np.divide(blocks(x * weight), wm, out=np.zeros_like(wm), where=wm > 1e-6), wm


def _upsample(x, step, shape):
    """Bilinear upsampling of a block-mean grid back to `shape` (pixel centres aligned)."""
    if step == 1:
        return x
    return affine_transform(
        x, [1 / step, 1 / step], offset=0.5 / step - 0.5, output_shape=shape, order=1, mode="nearest"
    ).astype(np.float32)


def _smoothstep(e0, e1, x):
    t = np.clip((x - np.float32(e0)) / np.float32(e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _guided_coeffs(p, radius, eps, weight=None):
    """Self-guided filter (He et al.) coefficients: the filtered image is a·p + b.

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
    return box(a), box(b)


# --- stage 2: tone map -------------------------------------------------------------

def _lut_ev():
    return np.linspace(LUT_MIN_EV, LUT_MAX_EV, LUT_N)


def _scene_lut(contrast, whites, blacks):
    """Scene luminance (as stops from grey) -> display luminance, for raw files."""
    c = contrast / 100
    slope = 1 + (CONTRAST_UP if c >= 0 else CONTRAST_DOWN) * c
    wl = GREY * 2 ** (WHITE_EV - WHITES_EV * whites / 100)  # scene level that reaches white
    pre = 1 + GREY / wl  # keeps grey near grey
    y = GREY * np.exp2(_lut_ev() * slope) * pre
    o = np.minimum(y * (1 + y / (wl * wl)) / (1 + y), 1.0)  # extended Reinhard shoulder
    b = blacks / 100
    if b < 0:
        k, e = -b * BLACKS_CRUSH, 0.004

        def soft(v):  # smooth max(0, v - k), a soft knee
            return ((v - k) + np.sqrt((v - k) ** 2 + e * e)) * 0.5

        o = (soft(o) - soft(0.0)) / (soft(1.0) - soft(0.0))
    elif b > 0:
        k = b * BLACKS_LIFT
        o = k + (1 - k) * o
    return np.clip(o, 0, 1).astype(np.float32)


def _display_lut(contrast, whites, blacks):
    """Identity at neutral settings, for already-rendered (display-referred) files."""
    c, w, b = contrast / 100, whites / 100, blacks / 100
    m = GREY ** (1 / 2.2)
    p = (GREY * np.exp2(_lut_ev())) ** (1 / 2.2)
    inside = p <= 1
    # S-curve anchored at 0, grey and 1; (1 - (2p - 1)²) is a parabola that is 0 at the ends.
    q = p + c * 0.35 * (p - m) * (1 - (2 * p - 1) ** 2)
    q = q + w * 0.12 * _smoothstep(0.45, 1.0, q) * (1 - q * 0.5)
    q = q + b * 0.07 * (1 - _smoothstep(0.0, 0.45, q)) * np.minimum(q * 2, 1)
    p = np.where(inside, q, p + w * 0.06)
    o = np.maximum(p, 0) ** 2.2
    d = np.minimum(np.maximum(o - 0.95, 0), 0.1)  # short shoulder: 0.95 -> 1.0
    o = np.where(o > 0.95, 0.95 + d - d * d / 0.2, o)
    return np.clip(o, 0, 1).astype(np.float32)


def _apply_tone_map(rgb, alpha, lut, ctx):
    """Map luminance through the table and scale colour by the same ratio, in place.

    Colour that would still exceed white after that is desaturated towards the
    mapped grey level instead of clipping per channel.
    """
    if alpha is not None:
        np.divide(rgb, alpha[..., None], out=rgb, where=alpha[..., None] > 0)  # to straight colour
    y = ctx.luminance(rgb)
    ev = _stops(y)
    f = (np.clip(ev, LUT_MIN_EV, LUT_MAX_EV) - LUT_MIN_EV) / (LUT_MAX_EV - LUT_MIN_EV) * (LUT_N - 1)
    o = np.interp(f, np.arange(LUT_N), lut).astype(np.float32)
    below = ev < LUT_MIN_EV
    if below.any():
        o[below] *= y[below] / np.float32(GREY * 2 ** LUT_MIN_EV)
    o[y <= 0] = 0
    ratio = np.divide(o, y, out=np.zeros_like(o), where=y > 1e-9)
    rgb *= ratio[..., None]

    mx = rgb.max(axis=2)
    over = mx > 1
    if over.any():
        t = np.clip((mx[over] - 1) / np.maximum(mx[over] - o[over], 1e-6), 0, 1)[:, None]
        rgb[over] += (o[over][:, None] - rgb[over]) * t
    np.clip(rgb, 0, 1, out=rgb)
    if alpha is not None:
        rgb *= alpha[..., None]
