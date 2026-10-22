"""Exposure, Contrast, Highlights, Shadows, Whites and Blacks, Lightroom-style.

Structure adapted from LightCraft (https://github.com/storytold/lightcraft, MIT OR
Apache-2.0), crates/pipeline/src/{finish,local,tone}.rs, an open-source Lightroom
replacement tuned against Lightroom's renders; the slider ranges are our own. Two stages:

1. Scene-linear:
   - Exposure multiplies by 2**stops.
   - Highlights and Shadows are local: a gain in stops driven by an edge-aware base
     layer of log luminance (a fast guided filter of a small median), so the adjustment
     follows regions and fine detail keeps its contrast. Which tones they act on is
     decided on the display tone scale (where the base will land on screen, gamma 2.2):
     each mask is a broad bump that is zero at black and white, so Shadows lifts
     shadows without lifting the black point, and Highlights holds white.
2. Tone map, scene light -> display light (0..1):
   - "adobe" (default, for raw files): Adobe's default raw rendering from the DNG SDK
     reference renderer (imgfx.acr3): the exposure ramp with its 0.5 % black clip, the
     "ACR3" tone curve, then Contrast/Whites/Blacks on the display tone scale, all as
     one curve applied with Adobe's RGBTone method (largest and smallest channel through
     the curve, the middle one between them). Per-channel like this, the curve also
     raises saturation where it is steep, as Lightroom's does.
   - "scene": an extended Reinhard shoulder rolls highlights into a white point that
     Whites moves, Contrast is an S-curve about grey on the display tone scale, Blacks
     bends the toe; applied to luminance with colour following as a ratio (saturation kept).
   - "display" (rendered files such as JPEG): identity at neutral settings, with the
     same Contrast S-curve and gamma-2.2 Whites/Blacks curves anchored at black and white.

The output is display-referred: values are in 0..1. Alpha is carried through unchanged.
The constants below are the knobs to experiment with: edit, save, Ctrl+R.
"""

import numpy as np
from scipy.ndimage import affine_transform, median_filter, uniform_filter

from imgfx.acr3 import DEFAULT_BLACK, acr3, exposure_ramp, exposure_tone, rgb_tone

NAME = "Lighting"
CATEGORY = "Finishing"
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
    "tone_map":   {"type": "enum",  "default": "adobe", "options": ["adobe", "scene", "display"],
                   "default_for": {"display": "display"}},
}

GREY = 0.18

# Highlights / Shadows (stage 1). Masks are bumps t**a * (1 - t)**b on the displayed tone
# scale t of the active tone map (0 = black, 1 = white, gamma 2.2), scaled to peak at 1.
# The peak sits at a / (a + b); larger exponents make the bump narrower. The exponent
# next to an end (a for black, b for white) sets how firmly that end is held.
# The pairs below are tuned so the two sliders mirror each other on screen with the
# adobe tone map: at ±100 each moves tones by up to ~0.4 on the displayed scale, and
# keeps at least half of that to 0.06 past the middle (Shadows 0.16-0.56, Highlights
# 0.44-1.0). The gain is in stops while ACR3's slope varies, which is why the bumps
# themselves are not mirror images.
SHADOW_STOPS = 2.2          # gain in stops at ±100 where the shadow mask is 1
SHADOW_BUMP = (1.5, 3.5)    # peak at t = 0.3
HIGHLIGHT_STOPS = 2.0       # gain in stops at ±100 where the highlight mask is 1
HIGHLIGHT_BUMP = (3.5, 2.0)  # peak at t ≈ 0.64
# Pulling highlights down (< 0) keeps full strength above the peak, so the brightest
# areas, including those past white, are recovered; pushing them up fades out at white.
# Shadows always fades to zero at black, so the black point holds.
BASE_RADIUS = 0.015         # guided-filter radius of the base layer, fraction of the long side
BASE_EPS = 0.35             # guided-filter epsilon in stops²: edges of more than ~0.6 stop are kept
BASE_GRID = 1000            # long side (px) of the grid the base is computed on, at any image size;
                            # a 3×3 median there (≈0.15 % of the long side) makes finer lines detail

# Tone map (stage 2)
CONTRAST_POWER = 1.25       # contrast = ±100 sets the S-curve's slope at grey to 2**±CONTRAST_POWER (as RapidRAW)
WHITE_EV = 2.9              # stops above grey that reach display white
WHITES_EV = 1.6             # how far Whites = ±100 moves the white point, in stops
BLACKS_CRUSH = 0.035        # display level crushed to black at blacks = -100
BLACKS_LIFT = 0.03          # display level black is lifted to at blacks = +100

# Adobe tone map: Adobe adds a per-camera "baseline exposure" (in its camera profiles,
# not published) before the ramp. 0 renders the raw data as decoded.
ADOBE_BASELINE_EV = 0.0
ADOBE_BLACK = DEFAULT_BLACK  # black clip of the exposure ramp (DNG SDK default 0.005)
ADOBE_LUT_N = 4096           # samples of the combined curve over linear 0..1
# ACR3 renders grey high (0.64 on the gamma-2.2 tone scale), which would leave Contrast
# little room above it; pivot at the middle of the scale instead (as RapidRAW does).
ADOBE_CONTRAST_PIVOT = 0.5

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
        t = _display_tone(base, tone_map)
        del base
        delta = np.zeros_like(t)
        if shadows:
            delta += np.float32(shadows / 100 * SHADOW_STOPS) * _bump(t, *SHADOW_BUMP)
        if highlights:
            wh = _bump(t, *HIGHLIGHT_BUMP)
            if highlights < 0:
                a, b = HIGHLIGHT_BUMP
                wh = np.where(t >= a / (a + b), np.float32(1), wh)
            delta += np.float32(highlights / 100 * HIGHLIGHT_STOPS) * wh
            del wh
        del t
        rgb *= np.exp2(delta)[..., None]
        del delta

    if tone_map == "adobe":
        _apply_adobe(rgb, alpha, _adobe_lut(contrast, whites, blacks))
    else:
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


def _display_tone(ev, tone_map):
    """Where scene levels (stops from grey) land on screen: the displayed tone scale
    (gamma 2.2) of the active tone map at neutral settings, so the masks don't move
    with the other sliders. Shadows and Highlights act on what you see as shadows and
    highlights. The scene curve is unclipped, so levels past white keep rising above 1;
    ACR3 stops at 1, which the Highlights plateau above its peak covers.
    """
    y = np.float32(GREY) * np.exp2(ev)
    if tone_map == "adobe":
        return _adobe_base(y) ** np.float32(1 / 2.2)
    if tone_map == "scene":
        wl = GREY * 2 ** WHITE_EV
        y = y * np.float32(1 + GREY / wl)
        y = y * (1 + y / np.float32(wl * wl)) / (1 + y)
    return np.maximum(y, 0) ** np.float32(1 / 2.2)


def _bump(t, a, b):
    """t**a * (1 - t)**b scaled to peak at 1, zero at t <= 0 and t >= 1."""
    peak = a / (a + b)
    t = np.clip(t, 0, 1)
    return (t / peak) ** np.float32(a) * ((1 - t) / (1 - peak)) ** np.float32(b)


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


def _contrast_curve(p, contrast, pivot):
    """S-curve on the display tone scale through (0, 0), (pivot, pivot) and (1, 1).

    Each half is Schlick's rational bias curve, t / ((1/a - 2)(1 - t) + 1): monotone,
    slope 2**(±CONTRAST_POWER) at the pivot and its reciprocal at black and white, so
    the ends bend smoothly instead of crushing or lifting abruptly. Values above 1
    (past white) are left alone.
    """
    if contrast == 0:
        return p
    g = 2.0 ** (CONTRAST_POWER * contrast / 100)  # slope at the pivot
    k = g - 1  # 1/a - 2 with a = 1 / (1 + g)

    def bias(t):
        return t / (k * (1 - t) + 1)

    lo = pivot * bias(np.clip(p / pivot, 0, 1))
    hi = 1 - (1 - pivot) * bias(np.clip((1 - p) / (1 - pivot), 0, 1))
    return np.where(p < pivot, lo, np.where(p <= 1, hi, p))


def _scene_lut(contrast, whites, blacks):
    """Scene luminance (as stops from grey) -> display luminance, for raw files."""
    wl = GREY * 2 ** (WHITE_EV - WHITES_EV * whites / 100)  # scene level that reaches white
    pre = 1 + GREY / wl  # keeps grey near grey
    y = GREY * np.exp2(_lut_ev()) * pre
    o = np.minimum(y * (1 + y / (wl * wl)) / (1 + y), 1.0)  # extended Reinhard shoulder
    if contrast:
        g = GREY * pre
        pivot = (g * (1 + g / (wl * wl)) / (1 + g)) ** (1 / 2.2)  # where grey lands
        o = _contrast_curve(o ** (1 / 2.2), contrast, pivot) ** 2.2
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


def _display_adjust(o, contrast, whites, blacks, pivot):
    """Contrast, Whites and Blacks on display-linear values `o`, worked on the gamma-2.2
    tone scale. `pivot` is where grey sits on that scale. Values above 1 only get Whites."""
    w, b = whites / 100, blacks / 100
    p = np.maximum(o, 0) ** (1 / 2.2)
    inside = p <= 1
    q = _contrast_curve(p, contrast, pivot)
    q = q + w * 0.12 * _smoothstep(0.45, 1.0, q) * (1 - q * 0.5)
    q = q + b * 0.07 * (1 - _smoothstep(0.0, 0.45, q)) * np.minimum(q * 2, 1)
    p = np.where(inside, q, p + w * 0.06)
    return np.maximum(p, 0) ** 2.2


def _display_lut(contrast, whites, blacks):
    """Identity at neutral settings, for already-rendered (display-referred) files."""
    o = _display_adjust(GREY * np.exp2(_lut_ev()), contrast, whites, blacks, GREY ** (1 / 2.2))
    d = np.minimum(np.maximum(o - 0.95, 0), 0.1)  # short shoulder: 0.95 -> 1.0
    o = np.where(o > 0.95, 0.95 + d - d * d / 0.2, o)
    return np.clip(o, 0, 1).astype(np.float32)


def _adobe_base(x):
    """Adobe's default rendering of linear values: exposure ramp, exposure tone, ACR3."""
    ramped = exposure_ramp(x, ADOBE_BASELINE_EV, ADOBE_BLACK)
    return acr3(exposure_tone(ramped, ADOBE_BASELINE_EV))


def _adobe_lut(contrast, whites, blacks):
    """The whole Adobe-mode curve, sampled over linear inputs 0..1."""
    o = _adobe_base(np.linspace(0, 1, ADOBE_LUT_N, dtype=np.float32))
    if contrast or whites or blacks:
        o = _display_adjust(o, contrast, whites, blacks, ADOBE_CONTRAST_PIVOT)
    return np.clip(o, 0, 1).astype(np.float32)


def _apply_adobe(rgb, alpha, lut):
    """Apply the Adobe-mode curve with RGBTone, in place (on straight colour)."""
    if alpha is not None:
        np.divide(rgb, alpha[..., None], out=rgb, where=alpha[..., None] > 0)
    grid = np.arange(ADOBE_LUT_N, dtype=np.float32)

    def curve(v):
        return np.interp(v * (ADOBE_LUT_N - 1), grid, lut).astype(np.float32)

    rgb_tone(rgb, curve)
    if alpha is not None:
        rgb *= alpha[..., None]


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
