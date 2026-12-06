"""Light: Lightroom-style light controls on perceptual lightness.

Replaces the earlier Light and Lighting operators (saved Lighting stages load as this
one). Every tonal adjustment works on toe-corrected OKLab lightness Lr (imgfx.color.toe:
0 = black, 1 = white, close to CIE L*/100, so it is perceptually even right down to
black, where OKLab's own L is squeezed and shifts there hardly show). Hue never changes;
chroma follows the tone changes as a per-channel curve would (steeper tones, more
colour), and any colour that would leave the gamut has its chroma reduced until it fits.
Nothing is clipped per channel, so ramps stay smooth and hues never shift.

Steps:
1. Exposure multiplies scene-linear light by 2**stops.
2. Tone curve. "adobe raw" (the default for raw and linear files) applies Adobe's
   default raw rendering (DNG SDK exposure ramp + ACR3 curve, imgfx.acr3) to each
   pixel's lightness, and takes the chroma Adobe's per-channel rendering would give
   (its saturation boost) while keeping the hue. "none" (the default for JPEGs and
   other already-rendered images) leaves the pixel as it is, except that positive
   Exposure rolls the brightest tones smoothly into white.
3. Highlights and Shadows shift Lr by up to ±SHIFT at ±100. How much a pixel moves is
   set by an edge-aware smooth version of Lr (imgfx.filters), so regions move together
   and fine detail keeps its contrast. The masks are mirror-image bumps: zero at black
   (Shadows keeps the black point), and Highlights pulled down keeps full strength up
   to and past white so blown areas are recovered.
4. Global curves on Lr, in this order:
   - Contrast: an S-curve about the middle of Lr (about sRGB 119), slope
     2**(±CONTRAST_POWER) there at ±100.
   - Whites moves the white point: +100 brings Lr = 1 - WHITES_RANGE to white (the
     tones above it clip, through a short soft knee), -100 brings white down to
     1 - WHITES_RANGE. The change fades towards black as (x / white point)**3, so
     mid-tones move a little and the black point not at all.
   - Blacks moves the black point the same way: -100 crushes Lr = BLACKS_RANGE to black,
     +100 lifts black to BLACKS_RANGE; the change fades towards white.
   Opposite settings of each are exact inverses (apart from what + clips).
5. Chroma: Contrast scales chroma by its slope (in OKLab L) to the power CHROMA_SLOPE,
   as a per-channel curve does, so it adds colour where it steepens tones and takes it
   away where it flattens them. Highlights, Shadows, Whites and Blacks carry chroma
   along with lightness, partly (CHROMA_FOLLOW); by slope, colours that Whites clips
   would turn pale just short of white.
6. Back to linear RGB, inside the gamut without changing hue: colours too bright for it
   are scaled down as a whole (keeping their saturation, as a clipped channel would),
   and colours too saturated for it get soft chroma compression at constant lightness,
   rolling smoothly into the edge so gradients don't crease. Fully saturated colours
   lose ~2-3 % chroma. The output is display-referred (0..1).

The constants below are the knobs to experiment with: edit, save, Ctrl+R.
"""

import numpy as np
from scipy.ndimage import map_coordinates

from imgfx.acr3 import acr3, exposure_ramp, rgb_tone
from imgfx.color import LUMINANCE_WEIGHTS, oklab_to_rgb, rgb_to_oklab, toe, toe_inv
from imgfx.filters import edge_aware_base

NAME = "Light"
CATEGORY = "Finishing"
DESCRIPTION = "Exposure, contrast, highlights, shadows, whites, blacks on perceptual lightness: hues never shift, colours never clip."
INPUTS = ["image"]
OUTPUT = "same"
PARAMS = {
    "exposure":   {"type": "float", "default": 0.0, "min": -5.0, "max": 5.0, "step": 0.01},
    "contrast":   {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "highlights": {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "shadows":    {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "whites":     {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "blacks":     {"type": "int",   "default": 0,   "min": -100, "max": 100},
    "tone_curve": {"type": "enum",  "default": "adobe raw", "options": ["adobe raw", "none"],
                   "default_for": {"display": "none"}},
}

# Highlights / Shadows: masks are bumps x**a * (1 - x)**b on Lr scaled to peak at 1 (peak
# at a / (a + b)); the two are mirror images, so the sliders mirror each other.
SHADOW_SHIFT = 0.22         # largest change in Lr at shadows = ±100
HIGHLIGHT_SHIFT = 0.22      # largest change in Lr at highlights = ±100
SHADOW_BUMP = (1.5, 3.5)    # peak at Lr = 0.3
HIGHLIGHT_BUMP = (3.5, 1.5)  # peak at Lr = 0.7
MIN_SLOPE = 0.3             # Shadows + Highlights together never flatten tones more than this
SHOULDER_START = 0.75       # tone curve "none" with Exposure > 0: lightness above this rolls into white
BASE_EPS = 0.01             # edge-aware base: lightness edges above ~0.1 are kept
BASE_RADIUS = 0.015         # neighbourhood radius, fraction of the long side

# Global curves on Lr
CONTRAST_POWER = 1.75       # contrast = ±100 sets the S-curve's slope at the pivot to 2**±CONTRAST_POWER
CONTRAST_PIVOT = 0.5        # middle of the lightness scale (about sRGB 119)
WHITES_RANGE = 0.25         # whites = +100 clips Lr above 1 - this; -100 brings white down to 1 - this
BLACKS_RANGE = 0.18         # blacks = -100 crushes Lr below this; +100 lifts black to this
END_FADE = 3                # Whites / Blacks fade towards the other end as a power of the distance
CLIP_KNEE = 0.05            # half-width of the soft knee where Whites + / Blacks - clip, at ±100

# Colour
CHROMA_SLOPE = 0.4          # Contrast scales chroma by its slope ** this (1 = a per-channel curve)
CHROMA_SLOPE_GAIN = (0.3, 2.5)  # limits on that scale
CHROMA_FOLLOW = 0.5         # Highlights, Shadows, Whites, Blacks: chroma scales with (new L / old L) ** this; 0 keeps
                            # chroma as is, 1 keeps saturation but amplifies chroma noise in lifted shadows.
CHROMA_MAX_GAIN = 2.0       # cap on that scale, so lifted near-blacks don't turn garish
CURVE_CHROMA_MAX_GAIN = 4.0  # cap on the tone curve's chroma change
GAMUT_KNEE = 0.9            # chroma above this fraction of the maximum (at that lightness and hue) is compressed
GAMUT_TOLERANCE = 0.015     # relative to luminance: OKLab's constant-hue lines bulge out of sRGB
                            # along its blue edge, by up to 1.08 % of luminance (measured)
_CMAX_L, _CMAX_H = 129, 361  # resolution of the max-chroma table (lightness × hue)

_CURVE_LUT_N = 4096
_GRID_TOP = 2.0             # the global curves are tabulated on Lr 0.._GRID_TOP; above it they are shifted lines
_GRID = np.linspace(0, _GRID_TOP, 4001, dtype=np.float32)


def run(image, exposure, contrast, highlights, shadows, whites, blacks, tone_curve, ctx):
    if image.ndim != 3:
        raise ValueError("Light needs an rgb or rgba image, not a scalar mask")
    out = image.astype(np.float32, copy=True)
    rgb = out[..., :3]
    alpha = out[..., 3] if out.shape[2] == 4 else None
    if alpha is not None:
        np.divide(rgb, alpha[..., None], out=rgb, where=alpha[..., None] > 0)  # straight colour
    rgb *= np.float32(2.0 ** exposure)

    lab = rgb_to_oklab(rgb)
    l0 = lab[..., 0].copy()
    l_curve = _tone_curve(l0, tone_curve, exposure)
    chroma = _tone_curve_chroma_gain(rgb, lab, l0, l_curve, tone_curve)
    tone = toe(l_curve)

    if highlights or shadows:
        smooth = edge_aware_base(tone, BASE_EPS, BASE_RADIUS, weight=alpha)
        tone += _local_shift(smooth, shadows, highlights)
        del smooth
        # Chroma follows the local change in lightness, partly (lifting noisy shadows with
        # full chroma amplifies colour noise).
        l_local = toe_inv(tone)
        gain = np.divide(l_local, l_curve, out=np.ones_like(l0), where=l_curve > 1e-4)
        chroma *= np.clip(gain, 0, CHROMA_MAX_GAIN) ** np.float32(CHROMA_FOLLOW)
    else:
        l_local = np.maximum(l_curve, 0)

    if contrast:
        curve = _global_curve(contrast, 0, 0)
        tone = _apply_curve(tone, curve)
        chroma *= _chroma_slope(curve, l_local)
    if whites or blacks:
        # Not by slope: where Whites clips, the slope drops to 0, and bright saturated
        # colours would turn pale just short of white.
        before = toe_inv(tone)
        tone = _apply_curve(tone, _global_curve(0, whites, blacks))
        gain = np.divide(toe_inv(tone), before, out=np.ones_like(l0), where=before > 1e-4)
        chroma *= np.clip(gain, 0, CHROMA_MAX_GAIN) ** np.float32(CHROMA_FOLLOW)
    lightness = toe_inv(tone)
    # Past white is left to the gamut step; toe_inv maps negatives to black.

    lab[..., 0] = lightness
    lab[..., 1:] *= chroma[..., None]
    rgb[...] = _to_rgb_in_gamut(lab)
    # Rounding only. The small negatives GAMUT_TOLERANCE allows are kept: clipping them
    # would shift lightness and hue; the display clips them.
    np.minimum(rgb, 1, out=rgb)
    if alpha is not None:
        rgb *= alpha[..., None]
    return out


# --- tone curve (OKLab L) ---------------------------------------------------------

def _tone_curve(l0, tone_curve, exposure):
    """Scene lightness -> displayed lightness. Past white it keeps rising (slope 1),
    so Highlights can still pull those values back; the gamut step brings the rest in."""
    if tone_curve == "none":
        return _shoulder(l0, 2.0 ** (max(exposure, 0.0) / 3))
    grid = np.linspace(0, 1, _CURVE_LUT_N, dtype=np.float32)
    # Treat each pixel's lightness as that of a grey and run it through Adobe's curve.
    lut = np.cbrt(acr3(exposure_ramp(grid ** 3)))
    inside = np.interp(np.clip(l0, 0, 1) * (_CURVE_LUT_N - 1), np.arange(_CURVE_LUT_N), lut).astype(np.float32)
    return inside + np.maximum(l0 - 1, 0)


def _shoulder(x, white):
    """For an already-rendered image brightened by Exposure: the image's own white now
    sits at lightness `white` (> 1). Below SHOULDER_START nothing changes; above it the
    tones roll smoothly into 1, which `white` reaches exactly: x -> S + (1 - S)(1 - (1 - u)**n)
    with u = (x - S) / (white - S) and n = (white - S) / (1 - S), so the slope is 1 where the
    shoulder starts and 0 at white. With white = 1 (Exposure <= 0) it is the identity."""
    x = x.astype(np.float32, copy=True)
    if white <= 1:
        return x
    start = np.float32(SHOULDER_START)
    n = np.float32((white - SHOULDER_START) / (1 - SHOULDER_START))
    u = np.clip((x - start) / np.float32(white - SHOULDER_START), 0, 1)
    return np.where(x > start, start + (1 - start) * (1 - (1 - u) ** n), x)


def _tone_curve_chroma_gain(rgb, lab, l0, l_curve, tone_curve):
    """How the tone curve changes each pixel's chroma.

    "adobe raw": the chroma Adobe's own per-channel rendering (RGBTone) gives the pixel.
    Curving the strongest and weakest channel separately raises saturation where the
    curve is steep, e.g. in dark dusk blues; following lightness alone can't do that.
    Only its chroma is used: lightness and hue stay Light's own. "none": chroma follows
    the shoulder's compression of lightness, partly.
    """
    if tone_curve == "none":
        gain = np.divide(l_curve, l0, out=np.ones_like(l0), where=l0 > 1e-4)
        return np.clip(gain, 0, CHROMA_MAX_GAIN) ** np.float32(CHROMA_FOLLOW)
    grid = np.linspace(0, 1, _CURVE_LUT_N, dtype=np.float32)
    table = acr3(exposure_ramp(grid))
    adobe = rgb_tone(np.array(rgb, dtype=np.float32), lambda v: np.interp(v * (_CURVE_LUT_N - 1), np.arange(_CURVE_LUT_N), table).astype(np.float32))
    c_adobe = np.hypot(*np.moveaxis(rgb_to_oklab(adobe)[..., 1:], -1, 0))
    c0 = np.hypot(lab[..., 1], lab[..., 2])
    return np.clip(np.divide(c_adobe, c0, out=np.ones_like(c0), where=c0 > 1e-5), 0, CURVE_CHROMA_MAX_GAIN)


# --- Highlights and Shadows (local, on Lr) -------------------------------------------

def _bump(x, a, b):
    """x**a * (1 - x)**b scaled to peak at 1, zero at x <= 0 and x >= 1."""
    peak = a / (a + b)
    x = np.clip(x, 0, 1)
    return (x / peak) ** np.float32(a) * ((1 - x) / (1 - peak)) ** np.float32(b)


_SHIFT_GRID = np.linspace(0, 1.5, 3001, dtype=np.float32)


def _shift_tables():
    """Full-strength (±100) shift curves on Lr, as (grid, shift) tables.

    Lifting shadows and pulling highlights down add a bump-shaped amount. Their
    opposites are the exact inverses of the matching curves (not the bump subtracted,
    which would fold over and reverse tones where the bump rises steeply), so every
    setting is monotone and -100 undoes +100.
    """
    x = _SHIFT_GRID
    a, b = HIGHLIGHT_BUMP
    lift_shadows = x + SHADOW_SHIFT * _bump(x, *SHADOW_BUMP)
    # Pulling highlights down keeps full strength from the peak up and past white.
    recover = np.where(x >= a / (a + b), np.float32(1), _bump(x, *HIGHLIGHT_BUMP))
    pull_highlights = x - HIGHLIGHT_SHIFT * recover
    push_highlights = np.interp(x, x - HIGHLIGHT_SHIFT * _bump(x, *HIGHLIGHT_BUMP), x)  # inverse
    darken_shadows = np.interp(x, lift_shadows, x)  # inverse
    return {
        ("shadows", 1): lift_shadows - x, ("shadows", -1): darken_shadows - x,
        ("highlights", 1): push_highlights - x, ("highlights", -1): pull_highlights - x,
    }


def _local_shift(smooth, shadows, highlights):
    """Change in Lr from Shadows and Highlights, both driven by the same smooth lightness.

    Each slider's shift is its full-strength curve scaled by |value| / 100, i.e. a blend
    of that curve with no change, which stays monotone.
    """
    tables = _shift_tables()
    total = np.zeros_like(_SHIFT_GRID)
    for name, value in (("shadows", shadows), ("highlights", highlights)):
        if value:
            total += abs(value) / 100 * tables[(name, 1 if value > 0 else -1)]
    total *= _overlap_scale(total)
    return np.interp(smooth, _SHIFT_GRID, total).astype(np.float32)


def _overlap_scale(shift):
    """1, or less when Shadows and Highlights together would squeeze the mid-tones so hard
    that tones reverse (e.g. shadows +100 with highlights -100): the largest scale
    that keeps the slope of Lr + shift at least MIN_SLOPE."""
    dx = np.diff(_SHIFT_GRID)

    def min_slope(k):
        return float((1 + np.diff(k * shift) / dx).min())

    if min_slope(1.0) >= MIN_SLOPE:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if min_slope(mid) >= MIN_SLOPE else (lo, mid)
    return lo


# --- Contrast, Whites and Blacks (global curves on Lr) ----------------------------------

def _contrast(x, contrast):
    """S-curve through (0, 0), (pivot, pivot), (1, 1); Schlick bias curve on each side.

    Monotone; slope 2**(±CONTRAST_POWER) at the pivot and its reciprocal at the ends,
    so black and white bend smoothly. Past white it goes on as a line with the slope it
    has at white, so values there (raw highlights) don't meet a kink.
    """
    if contrast == 0:
        return x
    g = np.float32(2.0 ** (CONTRAST_POWER * contrast / 100))
    k = g - 1
    p = np.float32(CONTRAST_PIVOT)

    def bias(t):
        return t / (k * (1 - t) + 1)

    lo = p * bias(np.clip(x / p, 0, 1))
    hi = 1 - (1 - p) * bias(np.clip((1 - x) / (1 - p), 0, 1))
    return np.where(x < p, lo, np.where(x <= 1, hi, 1 + (x - 1) / g))


def _soft_ceiling(y, k):
    """min(y, 1) with a quadratic knee of half-width k: smooth and monotone."""
    if k <= 0:
        return np.minimum(y, 1)
    y = np.asarray(y, np.float32)
    knee = y - (y - (1 - k)) ** 2 / np.float32(4 * k)
    return np.where(y < 1 - k, y, np.where(y > 1 + k, np.float32(1), knee))


def _soft_floor(y, k):
    """max(y, 0) with a quadratic knee of half-width k: smooth and monotone."""
    return 1 - _soft_ceiling(1 - np.asarray(y, np.float32), k)


def _whites(x, whites):
    """Move the white point. The + curve, x + (1 - wp)(x / wp)**END_FADE, brings Lr = wp
    to 1 (and is then clipped softly); - is its exact inverse, which brings 1 down to wp."""
    if whites == 0:
        return x
    w = abs(whites) / 100
    wp = np.float32(1 - WHITES_RANGE * w)

    def lift(v):
        return v + (1 - wp) * (np.maximum(v, 0) / wp) ** END_FADE

    if whites > 0:
        return _soft_ceiling(lift(x), CLIP_KNEE * w)
    g = _GRID * np.float32(1.5)  # lift(g) must reach past the largest input
    return np.interp(x, lift(g), g).astype(np.float32)


def _blacks(x, blacks):
    """Move the black point. The - curve, x - bp((1 - x) / (1 - bp))**END_FADE, brings Lr = bp
    to 0 (and is then clipped softly); + is its exact inverse, which lifts 0 to bp."""
    if blacks == 0:
        return x
    b = abs(blacks) / 100
    bp = np.float32(BLACKS_RANGE * b)

    def crush(v):
        return v - bp * (np.maximum(1 - v, 0) / (1 - bp)) ** END_FADE

    if blacks < 0:
        return _soft_floor(crush(x), CLIP_KNEE * b)
    return np.interp(x, crush(_GRID), _GRID).astype(np.float32)


def _global_curve(contrast, whites, blacks):
    """Contrast, then Whites, then Blacks, tabulated on _GRID (Lr)."""
    return _blacks(_whites(_contrast(_GRID, contrast), whites), blacks).astype(np.float32)


def _apply_curve(x, curve):
    """The tabulated curve at x; beyond the table, a line of slope 1 from its end."""
    y = np.interp(x, _GRID, curve).astype(np.float32)
    past = x > _GRID_TOP
    if past.any():
        y[past] = curve[-1] + (x[past] - _GRID_TOP)
    return y


_L_GRID = np.linspace(0, 1.5, 3001, dtype=np.float32)


def _chroma_slope(curve, lightness):
    """Chroma scale from the curves' slope in OKLab L at each pixel's lightness, as a
    per-channel curve would give: steeper tones, more colour."""
    out_l = toe_inv(_apply_curve(toe(_L_GRID), curve))
    slope = np.gradient(out_l, _L_GRID)
    gain = np.clip(slope, *CHROMA_SLOPE_GAIN) ** np.float32(CHROMA_SLOPE)
    return np.interp(lightness, _L_GRID, gain).astype(np.float32)


# --- colour -----------------------------------------------------------------------

def _outside(rgb):
    """True where a linear RGB colour is outside the gamut. OKLab's constant-hue lines
    bulge slightly below 0 along sRGB's blue edge; a tolerance proportional to luminance
    absorbs that (and judges near-black colours as strictly as bright ones). The limit
    at 1 is strict."""
    tol = (GAMUT_TOLERANCE * np.clip(rgb @ LUMINANCE_WEIGHTS, 0, 1) + 1e-7)[..., None]
    return ((rgb < -tol) | (rgb > 1 + 1e-4)).any(axis=-1)


def _max_chroma(L, h):
    """Largest OKLab chroma inside the gamut at lightness L and hue angle h (bisection)."""
    lo, hi = np.zeros_like(L), np.full_like(L, 0.5)
    for _ in range(22):
        mid = (lo + hi) / 2
        inside = ~_outside(oklab_to_rgb(np.stack([L, mid * np.cos(h), mid * np.sin(h)], axis=-1)))
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return lo


_CMAX_TABLE = None


def _max_chroma_table():
    """_max_chroma on a lightness × hue grid, for a fast first estimate (cached)."""
    global _CMAX_TABLE
    if _CMAX_TABLE is None:
        L, h = np.meshgrid(np.linspace(0, 1, _CMAX_L, dtype=np.float32),
                           np.linspace(-np.pi, np.pi, _CMAX_H, dtype=np.float32), indexing="ij")
        _CMAX_TABLE = _max_chroma(L, h)
    return _CMAX_TABLE


def _scale_into_white(rgb):
    """Colours brighter than the gamut allows (a channel above 1) are scaled down as a
    whole until their brightest channel is 1. Scaling linear RGB uniformly keeps hue and
    saturation exactly (in OKLab it moves straight towards black), so an overexposed
    red stays red, as a clipped channel would, instead of bleaching towards white."""
    peak = rgb.max(axis=-1)
    over = peak > 1
    if over.any():
        rgb = rgb.copy()
        rgb[over] /= peak[over, None]
    return rgb


def _compress_chroma(lab):
    """Soft chroma compression at constant lightness and hue, for colours too saturated
    for the gamut (a channel below 0). Chroma up to GAMUT_KNEE of the maximum available at
    that lightness and hue is kept; above it, chroma rolls smoothly (tanh) towards the
    maximum without reaching it, so gradients that run into the edge stay smooth. The
    maximum comes from a table, refined exactly for colours near the edge (interpolation
    underestimates it at the gamut's sharp corners, the primaries)."""
    L = np.clip(lab[..., 0], 0, 1)
    a, b = lab[..., 1], lab[..., 2]
    c = np.hypot(a, b)
    h = np.arctan2(b, a)
    li = L * (_CMAX_L - 1)
    hi = (h + np.pi) / (2 * np.pi) * (_CMAX_H - 1)
    cmax = map_coordinates(_max_chroma_table(), [li, hi], order=1, mode="nearest").astype(np.float32)
    k = np.float32(GAMUT_KNEE)
    near = c > (k - 0.05) * cmax
    if near.any():
        cmax[near] = _max_chroma(L[near], h[near])
    rel = np.divide(c, cmax, out=np.zeros_like(c), where=cmax > 1e-6)
    over = rel > k
    scale = np.ones_like(c)
    scale[over] = (k + (1 - k) * np.tanh((rel[over] - k) / (1 - k))) / rel[over]
    scale[(cmax <= 1e-6) & (c > 0)] = 0  # black or white: no colour fits
    lab = lab.copy()
    lab[..., 1:] *= scale[..., None]
    return lab


def _to_rgb_in_gamut(lab):
    """OKLab -> linear RGB inside the gamut. Hue never changes.

    Too bright: scale down as a whole (keeps saturation). Too saturated: soft chroma
    compression at constant lightness. Then once more for brightness, since giving up
    chroma at constant lightness can lift a channel past 1 near white.
    """
    rgb = _scale_into_white(oklab_to_rgb(lab))
    rgb = oklab_to_rgb(_compress_chroma(rgb_to_oklab(rgb)))
    return _scale_into_white(rgb)
