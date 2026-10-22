"""Light: Lightroom-style light controls on perceptual lightness.

Every tonal adjustment changes only OKLab lightness L (0 = black, 1 = white,
perceptually even). Colour keeps its hue exactly; its chroma follows the change in
lightness, so saturation is kept, and any colour that would leave the target gamut
has its chroma reduced until it fits. Nothing is clipped per channel, so ramps stay
smooth and hues never shift at any slider setting.

Steps:
1. Exposure multiplies scene-linear light by 2**stops.
2. Base look ("auto" picks "none" for already-rendered sources such as JPEGs, "adobe"
   otherwise): "adobe" (raw files) applies Adobe's default raw rendering (DNG SDK
   exposure ramp + ACR3 curve, imgfx.acr3) to each pixel's lightness, and takes the
   chroma Adobe's per-channel rendering would give (its saturation boost) while
   keeping the hue; "none" (JPEGs and other rendered files) leaves the pixel as it is.
3. Highlights and Shadows shift L by up to ±SHIFT at ±100. How much a pixel moves
   is set by an edge-aware smooth version of L (imgfx.filters), so regions move
   together and fine detail keeps its contrast. The masks are mirror-image bumps on
   L: zero at black (Shadows keeps the black point), and Highlights pulled down keeps
   full strength up to and past white so blown areas are recovered.
4. Contrast (S-curve about the middle of L), Whites and Blacks are curves on L.
5. Back to linear ProPhoto RGB, inside the gamut without changing hue: colours too
   bright for it are scaled down as a whole (keeping their saturation, as a clipped
   channel would), and colours too saturated for it get soft chroma compression at
   constant lightness, rolling smoothly into the edge so gradients don't crease. Fully
   saturated colours lose ~2-3 % chroma. The output is display-referred (0..1).

The constants below are the knobs to experiment with: edit, save, Ctrl+R.
"""

import numpy as np
from scipy.ndimage import map_coordinates

from imgfx.acr3 import acr3, exposure_ramp, rgb_tone
from imgfx.color import LUMINANCE_WEIGHTS, PROPHOTO_TO_SRGB, oklab_to_prophoto, prophoto_to_oklab
from imgfx.filters import edge_aware_base

NAME = "Light"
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
    "base":       {"type": "enum",  "default": "auto", "options": ["auto", "adobe", "none"],
                   "label": "Base look"},
}

# Highlights / Shadows: masks are bumps L**a * (1 - L)**b scaled to peak at 1 (peak at
# a / (a + b)); the two are mirror images, so the sliders mirror each other.
SHADOW_SHIFT = 0.22         # largest change in L at shadows = ±100
HIGHLIGHT_SHIFT = 0.22      # largest change in L at highlights = ±100
SHADOW_BUMP = (1.5, 3.5)    # peak at L = 0.3
HIGHLIGHT_BUMP = (3.5, 1.5)  # peak at L = 0.7
MIN_SLOPE = 0.3             # Shadows + Highlights together never flatten tones more than this
SHOULDER_START = 0.75       # base "none" with Exposure > 0: lightness above this rolls into white
BASE_EPS = 0.01             # edge-aware base: lightness edges above ~0.1 are kept
BASE_RADIUS = 0.015         # neighbourhood radius, fraction of the long side

# Global curves on L
CONTRAST_POWER = 1.25       # contrast = ±100 sets the S-curve's slope at the pivot to 2**±CONTRAST_POWER
CONTRAST_PIVOT = 0.5        # middle of the lightness scale
WHITES_SHIFT = 0.12         # largest change in L at whites = ±100 (at white)
BLACKS_SHIFT = 0.08         # largest change in L at blacks = ±100 (at black)

# Colour
CHROMA_FOLLOW = 0.5         # chroma scales with (new L / old L) ** CHROMA_FOLLOW; 0 keeps chroma as is.
                            # 1 keeps saturation fully but also amplifies chroma noise in lifted shadows.
CHROMA_MAX_GAIN = 2.0       # cap on that scale, so lifted near-blacks don't turn garish
BASE_CHROMA_MAX_GAIN = 4.0  # cap on the base look's chroma change
GAMUT = "srgb"              # colours are brought inside this gamut: "srgb" (display) or "prophoto"
GAMUT_KNEE = 0.9            # chroma above this fraction of the maximum (at that lightness and hue) is compressed
GAMUT_TOLERANCE = 0.015     # relative to luminance: OKLab's constant-hue lines bulge out of sRGB
                            # along its blue edge, by up to 1.08 % of luminance (measured)
_CMAX_L, _CMAX_H = 129, 361  # resolution of the max-chroma table (lightness × hue)

_BASE_LUT_N = 4096


def run(image, exposure, contrast, highlights, shadows, whites, blacks, base, ctx):
    if image.ndim != 3:
        raise ValueError("Light needs an rgb or rgba image, not a scalar mask")
    if base == "auto":
        # An already-rendered image (e.g. a JPEG) has its look; raw data needs one.
        base = "none" if ctx.sources and ctx.sources[0].referred == "display" else "adobe"
    out = image.astype(np.float32, copy=True)
    rgb = out[..., :3]
    alpha = out[..., 3] if out.shape[2] == 4 else None
    if alpha is not None:
        np.divide(rgb, alpha[..., None], out=rgb, where=alpha[..., None] > 0)  # straight colour
    rgb *= np.float32(2.0 ** exposure)

    lab = prophoto_to_oklab(rgb)
    l0 = lab[..., 0].copy()
    lightness = _base_look(l0, base, exposure)
    l_base = lightness.copy()

    if highlights or shadows:
        smooth = edge_aware_base(lightness, BASE_EPS, BASE_RADIUS, weight=alpha)
        lightness = lightness + _local_shift(smooth, shadows, highlights)
        del smooth

    lightness = _curves(lightness, contrast, whites, blacks)
    np.maximum(lightness, 0, out=lightness)  # past white is left to the gamut step

    # Chroma: the base look sets it (see _base_chroma_gain); the sliders' change in L
    # then carries it along partly (lifting noisy shadows with full chroma amplifies
    # colour noise).
    rest_gain = np.divide(lightness, l_base, out=np.ones_like(l0), where=l_base > 1e-4)
    chroma = _base_chroma_gain(rgb, lab, l0, l_base, base) * np.clip(rest_gain, 0, CHROMA_MAX_GAIN) ** np.float32(CHROMA_FOLLOW)
    lab[..., 0] = lightness
    lab[..., 1:] *= chroma[..., None]
    rgb[...] = _to_rgb_in_gamut(lab)
    np.clip(rgb, 0, 1, out=rgb)  # rounding only: colours inside sRGB are inside the ProPhoto cube
    if alpha is not None:
        rgb *= alpha[..., None]
    return out


# --- lightness ------------------------------------------------------------------

def _base_look(l0, base, exposure):
    """Scene lightness -> displayed lightness. Past white it keeps rising (slope 1),
    so Highlights can still pull those values back; the gamut step brings the rest in."""
    if base == "none":
        return _shoulder(l0, 2.0 ** (max(exposure, 0.0) / 3))
    grid = np.linspace(0, 1, _BASE_LUT_N, dtype=np.float32)
    # Treat each pixel's lightness as that of a grey and run it through Adobe's curve.
    lut = np.cbrt(acr3(exposure_ramp(grid ** 3)))
    inside = np.interp(np.clip(l0, 0, 1) * (_BASE_LUT_N - 1), np.arange(_BASE_LUT_N), lut).astype(np.float32)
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


def _base_chroma_gain(rgb, lab, l0, l_base, base):
    """How the base look changes each pixel's chroma.

    "adobe": the chroma Adobe's own per-channel rendering (RGBTone) gives the pixel.
    Curving the strongest and weakest channel separately raises saturation where the
    curve is steep, e.g. in dark dusk blues; following lightness alone can't do that.
    Only its chroma is used: lightness and hue stay Light's own. "none": unchanged.
    """
    if base == "none":
        # The shoulder compresses lightness near white; chroma follows (partly) as for the sliders.
        gain = np.divide(l_base, l0, out=np.ones_like(l0), where=l0 > 1e-4)
        return np.clip(gain, 0, CHROMA_MAX_GAIN) ** np.float32(CHROMA_FOLLOW)
    grid = np.linspace(0, 1, _BASE_LUT_N, dtype=np.float32)
    table = acr3(exposure_ramp(grid))
    adobe = rgb_tone(np.array(rgb, dtype=np.float32), lambda v: np.interp(v * (_BASE_LUT_N - 1), np.arange(_BASE_LUT_N), table).astype(np.float32))
    c_adobe = np.hypot(*np.moveaxis(prophoto_to_oklab(adobe)[..., 1:], -1, 0))
    c0 = np.hypot(lab[..., 1], lab[..., 2])
    return np.clip(np.divide(c_adobe, c0, out=np.ones_like(c0), where=c0 > 1e-5), 0, BASE_CHROMA_MAX_GAIN)


def _bump(x, a, b):
    """x**a * (1 - x)**b scaled to peak at 1, zero at x <= 0 and x >= 1."""
    peak = a / (a + b)
    x = np.clip(x, 0, 1)
    return (x / peak) ** np.float32(a) * ((1 - x) / (1 - peak)) ** np.float32(b)


_SHIFT_GRID = np.linspace(0, 1.5, 3001, dtype=np.float32)


def _shift_tables():
    """Full-strength (±100) shift curves on L, as (grid, shift) tables.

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
    """Change in L from Shadows and Highlights, both driven by the same smooth lightness.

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
    that keeps the slope of L + shift at least MIN_SLOPE."""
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


def _smoothstep(e0, e1, x):
    t = np.clip((x - np.float32(e0)) / np.float32(e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _contrast(x, contrast):
    """S-curve through (0, 0), (pivot, pivot), (1, 1); Schlick bias curve on each side.

    Monotone; slope 2**(±CONTRAST_POWER) at the pivot and its reciprocal at the ends,
    so black and white bend smoothly. Values above 1 are left alone.
    """
    if contrast == 0:
        return x
    k = np.float32(2.0 ** (CONTRAST_POWER * contrast / 100) - 1)
    p = np.float32(CONTRAST_PIVOT)

    def bias(t):
        return t / (k * (1 - t) + 1)

    lo = p * bias(np.clip(x / p, 0, 1))
    hi = 1 - (1 - p) * bias(np.clip((1 - x) / (1 - p), 0, 1))
    return np.where(x < p, lo, np.where(x <= 1, hi, x))


def _curves(x, contrast, whites, blacks):
    x = _contrast(x, contrast)
    if whites:
        x = x + np.float32(whites / 100 * WHITES_SHIFT) * _smoothstep(0.5, 1.0, x)
    if blacks:
        x = x + np.float32(blacks / 100 * BLACKS_SHIFT) * (1 - _smoothstep(0.0, 0.5, x))
    return x


# --- colour -----------------------------------------------------------------------

def _outside(rgb):
    """True where a linear ProPhoto colour is outside GAMUT. OKLab's constant-hue lines
    bulge slightly below 0 along sRGB's blue edge; a tolerance proportional to luminance
    absorbs that (and judges near-black colours as strictly as bright ones). The limit
    at 1 is strict."""
    tol = (GAMUT_TOLERANCE * np.clip(rgb @ LUMINANCE_WEIGHTS, 0, 1) + 1e-7)[..., None]
    t = rgb @ PROPHOTO_TO_SRGB.T if GAMUT == "srgb" else rgb
    return ((t < -tol) | (t > 1 + 1e-4)).any(axis=-1)


def _max_chroma(L, h):
    """Largest OKLab chroma inside GAMUT at lightness L and hue angle h (bisection)."""
    lo, hi = np.zeros_like(L), np.full_like(L, 0.5)
    for _ in range(22):
        mid = (lo + hi) / 2
        inside = ~_outside(oklab_to_prophoto(np.stack([L, mid * np.cos(h), mid * np.sin(h)], axis=-1)))
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return lo


_CMAX_CACHE = {}


def _max_chroma_table():
    """_max_chroma on a lightness × hue grid, for a fast first estimate (cached)."""
    if GAMUT not in _CMAX_CACHE:
        L, h = np.meshgrid(np.linspace(0, 1, _CMAX_L, dtype=np.float32),
                           np.linspace(-np.pi, np.pi, _CMAX_H, dtype=np.float32), indexing="ij")
        _CMAX_CACHE[GAMUT] = _max_chroma(L, h)
    return _CMAX_CACHE[GAMUT]


def _scale_into_white(rgb):
    """Colours brighter than the gamut allows (a channel above 1) are scaled down as a
    whole until their brightest channel is 1. Scaling linear RGB uniformly keeps hue and
    saturation exactly (in OKLab it moves straight towards black), so an overexposed
    red stays red, as a clipped channel would, instead of bleaching towards white."""
    t = rgb @ PROPHOTO_TO_SRGB.T if GAMUT == "srgb" else rgb
    peak = t.max(axis=-1)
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
    """OKLab -> linear ProPhoto inside GAMUT. Hue never changes.

    Too bright: scale down as a whole (keeps saturation). Too saturated: soft chroma
    compression at constant lightness. Then once more for brightness, since giving up
    chroma at constant lightness can lift a channel past 1 near white.
    """
    rgb = _scale_into_white(oklab_to_prophoto(lab))
    rgb = oklab_to_prophoto(_compress_chroma(prophoto_to_oklab(rgb)))
    return _scale_into_white(rgb)
