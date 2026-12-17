"""Color math: transfer curves, working-space matrices, luminance, OKLab.

The working space is linear sRGB (Rec.709 primaries, D65 white). Every source
is converted into it on load; the display and exports apply the sRGB curve.
ProPhoto conversions remain for camera raw (LibRaw outputs ProPhoto) and for
Adobe's RGBTone (imgfx.acr3), which is defined in ProPhoto.
"""

from __future__ import annotations

import numpy as np

WORKING_SPACE = "linear sRGB (Rec.709, D65)"

# Row strips keep temporaries small when converting very large images.
STRIP_ROWS = 256

# --- chromaticities ----------------------------------------------------------

D50 = (0.3457, 0.3585)
D65 = (0.3127, 0.3290)
SRGB_PRIMARIES = ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06))
PROPHOTO_PRIMARIES = ((0.7347, 0.2653), (0.1596, 0.8404), (0.0366, 0.0001))

_BRADFORD = np.array(
    [[0.8951, 0.2664, -0.1614],
     [-0.7502, 1.7135, 0.0367],
     [0.0389, -0.0685, 1.0296]]
)


def _xy_to_xyz(xy) -> np.ndarray:
    x, y = xy
    return np.array([x / y, 1.0, (1 - x - y) / y])


def rgb_to_xyz_matrix(primaries, white) -> np.ndarray:
    """3×3 matrix taking linear RGB with these primaries to XYZ (Y of white = 1)."""
    p = np.column_stack([_xy_to_xyz(c) for c in primaries])
    s = np.linalg.solve(p, _xy_to_xyz(white))
    return p * s


def bradford(src_white, dst_white) -> np.ndarray:
    """Chromatic adaptation matrix in XYZ from one white point to another."""
    src = _BRADFORD @ _xy_to_xyz(src_white)
    dst = _BRADFORD @ _xy_to_xyz(dst_white)
    return np.linalg.inv(_BRADFORD) @ np.diag(dst / src) @ _BRADFORD


_SRGB_TO_XYZ_D65 = rgb_to_xyz_matrix(SRGB_PRIMARIES, D65)
_PROPHOTO_TO_XYZ_D50 = rgb_to_xyz_matrix(PROPHOTO_PRIMARIES, D50)

# Working space (linear sRGB) <-> linear ProPhoto, with Bradford adaptation D65 <-> D50.
_working_to_prophoto = np.linalg.inv(_PROPHOTO_TO_XYZ_D50) @ bradford(D65, D50) @ _SRGB_TO_XYZ_D65
WORKING_TO_PROPHOTO = _working_to_prophoto.astype(np.float32)
PROPHOTO_TO_WORKING = np.linalg.inv(_working_to_prophoto).astype(np.float32)

# Luminance (Y) weights for the working space: Rec.709's 0.2126, 0.7152, 0.0722.
LUMINANCE_WEIGHTS = _SRGB_TO_XYZ_D65[1].astype(np.float32)


# --- helpers -----------------------------------------------------------------

def apply_in_strips(fn, x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """out = fn(x), computed a strip of rows at a time. `out` may be `x`."""
    x = np.asarray(x, dtype=np.float32)
    if out is None:
        out = np.empty_like(x)
    if x.ndim == 0 or x.shape[0] <= STRIP_ROWS:
        out[...] = fn(x)
        return out
    for y in range(0, x.shape[0], STRIP_ROWS):
        out[y:y + STRIP_ROWS] = fn(x[y:y + STRIP_ROWS])
    return out


# --- transfer functions ------------------------------------------------------

def srgb_to_linear_block(x: np.ndarray) -> np.ndarray:
    # The linear segment also covers negatives, so out-of-range values round-trip.
    return np.where(
        x <= np.float32(0.04045),
        x * np.float32(1 / 12.92),
        ((np.maximum(x, np.float32(0.04045)) + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4),
    )


def linear_to_srgb_block(x: np.ndarray) -> np.ndarray:
    return np.where(
        x <= np.float32(0.0031308),
        x * np.float32(12.92),
        np.float32(1.055) * np.maximum(x, np.float32(0.0031308)) ** np.float32(1 / 2.4) - np.float32(0.055),
    )


def srgb_to_linear(x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Exact piecewise sRGB decode. `out` may be `x` for in-place conversion."""
    return apply_in_strips(srgb_to_linear_block, x, out)


def linear_to_srgb(x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Exact piecewise sRGB encode. `out` may be `x` for in-place conversion."""
    return apply_in_strips(linear_to_srgb_block, x, out)


# --- matrices ----------------------------------------------------------------

def apply_matrix(rgb: np.ndarray, m: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Apply a 3×3 matrix to the last axis of an ...×3 array. `out` may be `rgb`.

    Works on premultiplied data too, since the transform is linear.
    """
    mt = np.ascontiguousarray(m.T, dtype=np.float32)
    return apply_in_strips(lambda block: block @ mt, rgb, out)


def luminance(img: np.ndarray) -> np.ndarray:
    """Working-space luminance (H×W) of an rgb or rgba image."""
    return img[..., :3] @ LUMINANCE_WEIGHTS


# --- gamut compression ---------------------------------------------------------
# The ACES Reference Gamut Compression (Academy Color Encoding System, ACES 1.3,
# LMT.Academy.ReferenceGamutCompress), reimplemented. Per channel, it measures how far
# a colour is from the achromatic axis (its largest channel) relative to that axis:
# 1 at the gamut edge, more than 1 outside. Distances below a threshold are kept;
# above it they roll smoothly into the edge, reaching it exactly at the limit.
# Scene-linear values above 1 are fine: only ratios to the largest channel change.

GAMUT_THRESHOLD = (0.815, 0.803, 0.880)  # cyan, magenta, yellow (ACES defaults)
GAMUT_POWER = 1.2
# Farthest any colour of the ProPhoto cube (LibRaw's output) lies outside sRGB, rounded
# up, so every raw colour lands inside the gamut (cyan: ProPhoto's imaginary green).
PROPHOTO_GAMUT_LIMIT = (1.89, 1.15, 1.16)


def _compress_distance(d: np.ndarray, threshold: float, limit: float, power: float) -> np.ndarray:
    scale = (limit - threshold) / (((1 - threshold) / (limit - threshold)) ** -power - 1) ** (1 / power)
    n = np.maximum(d - threshold, 0) / np.float32(scale)
    compressed = threshold + scale * n / (1 + n ** np.float32(power)) ** np.float32(1 / power)
    return np.where(d < threshold, d, compressed).astype(np.float32)


def compress_gamut(
    rgb: np.ndarray,
    limit=PROPHOTO_GAMUT_LIMIT,
    threshold=GAMUT_THRESHOLD,
    power: float = GAMUT_POWER,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Bring colours with negative channels softly inside the gamut (...×3, straight colour).

    Colours within `threshold` of the edge are unchanged; colours at `limit` land on it.
    `out` may be `rgb`.
    """
    def block(x):
        ach = x.max(axis=-1, keepdims=True)
        mag = np.abs(ach)
        d = np.divide(ach - x, mag, out=np.zeros_like(x), where=mag > 0)
        dc = np.stack([_compress_distance(d[..., c], threshold[c], limit[c], power) for c in range(3)], axis=-1)
        return np.where(dc != d, ach - dc * mag, x)  # untouched channels pass through exactly

    return apply_in_strips(block, rgb, out)


# --- OKLab ---------------------------------------------------------------------
# Björn Ottosson's perceptual space (https://bottosson.github.io/posts/oklab/):
# L is perceived lightness (0 black, 1 white), a/b are opponent colour axes, so
# lightness can change without moving hue. Defined on XYZ with a D65 white.

_OKLAB_M1 = np.array(
    [[0.8189330101, 0.3618667424, -0.1288597137],
     [0.0329845436, 0.9293118715, 0.0361456387],
     [0.0482003018, 0.2643662691, 0.6338517070]]
)
_OKLAB_M2 = np.array(
    [[0.2104542553, 0.7936177850, -0.0040720468],
     [1.9779984951, -2.4285922050, 0.4505937099],
     [0.0259040371, 0.7827717662, -0.8086757660]]
)
_rgb_to_lms = _OKLAB_M1 @ _SRGB_TO_XYZ_D65
# Scale so white (1, 1, 1) lands exactly on L = 1, a = b = 0.
_rgb_to_lms = _rgb_to_lms / (_rgb_to_lms @ np.ones(3))[:, None]
RGB_TO_LMS = _rgb_to_lms.astype(np.float32)
LMS_TO_RGB = np.linalg.inv(_rgb_to_lms).astype(np.float32)
LMS_TO_OKLAB = _OKLAB_M2.astype(np.float32)
OKLAB_TO_LMS = np.linalg.inv(_OKLAB_M2).astype(np.float32)


def rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Working-space linear RGB (...×3) -> OKLab (...×3). Out-of-gamut values are allowed."""
    m1, m2 = RGB_TO_LMS.T, LMS_TO_OKLAB.T
    return apply_in_strips(lambda block: np.cbrt(block @ m1) @ m2, rgb)


def oklab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """OKLab (...×3) -> working-space linear RGB (...×3)."""
    m1, m2 = OKLAB_TO_LMS.T, LMS_TO_RGB.T
    return apply_in_strips(lambda block: ((block @ m1) ** 3) @ m2, lab)


# --- toe-corrected lightness ---------------------------------------------------------
# Björn Ottosson's "toe" (https://bottosson.github.io/posts/colorpicker/, MIT licence),
# reimplemented: OKLab lightness L remapped to Lr, which follows CIE L*/100 closely,
# including near black, where L itself is compressed (L = 0.08 is only 2/255 on screen,
# Lr = 0.08 is about 20/255). Both are 0 at black and 1 at white, and the toe keeps
# rising past 1. Okhsl uses it for its lightness.

_TOE_K1, _TOE_K2 = 0.206, 0.03
_TOE_K3 = (1 + _TOE_K1) / (1 + _TOE_K2)


def toe(L: np.ndarray) -> np.ndarray:
    """OKLab lightness L -> toe-corrected lightness Lr (negative L counts as 0)."""
    x = np.maximum(np.asarray(L, np.float32), 0)
    k1, k2, k3 = np.float32(_TOE_K1), np.float32(_TOE_K2), np.float32(_TOE_K3)
    u = k3 * x - k1
    return (np.float32(0.5) * (u + np.sqrt(u * u + 4 * k2 * k3 * x))).astype(np.float32)


def toe_inv(Lr: np.ndarray) -> np.ndarray:
    """Toe-corrected lightness Lr -> OKLab lightness L (negative Lr counts as 0)."""
    x = np.maximum(np.asarray(Lr, np.float32), 0)
    k1, k2, k3 = np.float32(_TOE_K1), np.float32(_TOE_K2), np.float32(_TOE_K3)
    return ((x * x + k1 * x) / (k3 * (x + k2))).astype(np.float32)


# --- Okhsv saturation --------------------------------------------------------------
# Björn Ottosson's Okhsv (https://bottosson.github.io/posts/colorpicker/, MIT licence),
# reimplemented here, vectorised. Its saturation works like HSV's: 0 for greys, 1 on the
# gamut edge from black to each hue's most saturated colour, low for tints near white.
# (Okhsl's saturation was tried first: it counts any faint tint near white as fully
# saturated, so highlights were selected as the most colourful pixels.) The cusp
# approximation (polynomial fit plus one Halley step) is his; near pure blue, where his
# choice of channel is slightly off and float noise could even pick the wrong one, it
# is refined here (within 0.5 % of the exact edge everywhere except two slivers of hue,
# about 0.06° each, just beside pure blue, where it is up to 9 % off).

_K_L = (0.3963377774, 0.2158037573)   # OKLab (a, b) -> l', m', s' (the cube roots of LMS)
_K_M = (-0.1055613458, -0.0638541728)
_K_S = (-0.0894841775, -1.2914855480)
_RGB_ROWS = np.array(dtype=np.float32, object=[[4.0767416621, -3.3077115913, 0.2309699292],     # LMS -> linear r, g, b
                      [-1.2684380046, 2.6097574011, -0.3413193965],
                      [-0.0041960863, -0.7034186147, 1.7076147010]])


def _ok_halley(s, a, b, w):
    """One Halley step towards the S where the channel with LMS row `w` reaches 0."""
    kl, km, ks = (k[0] * a + k[1] * b for k in (_K_L, _K_M, _K_S))
    l_, m_, s_ = 1 + s * kl, 1 + s * km, 1 + s * ks
    f = w[0] * l_ ** 3 + w[1] * m_ ** 3 + w[2] * s_ ** 3
    f1 = 3 * (w[0] * kl * l_ ** 2 + w[1] * km * m_ ** 2 + w[2] * ks * s_ ** 2)
    f2 = 6 * (w[0] * kl * kl * l_ + w[1] * km * km * m_ + w[2] * ks * ks * s_)
    return s - f * f1 / (f1 * f1 - 0.5 * f * f2)


# Polynomial first guesses of S for the red, green and blue channel reaching 0 (Ottosson).
_OK_K = np.array([[1.19086277, 1.76576728, 0.59662641, 0.75515197, 0.56771245],
                  [0.73956515, -0.45954404, 0.08285427, 0.12541070, 0.14503204],
                  [1.35733652, -0.00915799, -1.15130210, -0.50559606, 0.00692167]], np.float32)
_BLUE_CORNER = 0.005  # how close to pure blue's hue (both tests near 1) counts as its corner


def _ok_max_saturation(a, b):
    """Largest S = C / L inside the gamut for the unit hue direction (a, b)."""
    def guess(j, steps=1):
        k0, k1, k2, k3, k4 = _OK_K[j]
        s = k0 + k1 * a + k2 * b + k3 * a * a + k4 * a * b
        for _ in range(steps):
            s = _ok_halley(s, a, b, _RGB_ROWS[j])
        return s

    er, eg = -1.88170328 * a - 0.80936493 * b, 1.81444104 * a - 1.19445276 * b
    red, green = er > 1, eg > 1
    s = np.where(red, guess(0), np.where(green, guess(1), guess(2)))
    # Around pure blue, where red and green reach 0 together, the tests are a little off
    # (and float noise can even pick blue, which never applies there): the first of
    # red and green to reach 0 sets the edge.
    corner = (er > 1 - _BLUE_CORNER) & (eg > 1 - _BLUE_CORNER)
    return np.where(corner, np.minimum(guess(0, 3), guess(1, 3)), s)


def _ok_cusp(a, b):
    """(L, C) of the most saturated colour in the gamut along the unit hue (a, b)."""
    s_cusp = _ok_max_saturation(a, b)
    lms = np.stack([(1 + s_cusp * (k[0] * a + k[1] * b)) ** 3 for k in (_K_L, _K_M, _K_S)], axis=-1)
    l_cusp = np.cbrt(1 / (lms @ _RGB_ROWS.T).max(axis=-1))
    return l_cusp, l_cusp * s_cusp


_GREY_CHROMA = 1e-6  # float32 OKLab gives greys a chroma of up to about 6e-8


def okhsv_saturation(lab: np.ndarray) -> np.ndarray:
    """Okhsv saturation (0..1) of OKLab colours (...×3), the perceptual counterpart of
    HSV/HSB saturation: 0 for greys, 1 for colours on the gamut edge between black and
    the hue's most saturated colour (pure primaries, a dark red or a navy at the edge),
    and low for faint tints near white, however bright. Colours beyond the gamut
    (negative channels) count as 1; brighter than white is measured like the colour
    scaled down to white (only the ratio of chroma to lightness matters)."""
    lab = np.asarray(lab, np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    c = np.hypot(a, b)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ua = np.where(c > _GREY_CHROMA, a / c, np.float32(1))
        ub = np.where(c > _GREY_CHROMA, b / c, np.float32(0))
        l_cusp, c_cusp = _ok_cusp(ua, ub)
        s_max, t_max = c_cusp / l_cusp, c_cusp / (1 - l_cusp)
        s0 = np.float32(0.5)
        # The colour moved along its line from black to the triangle black–cusp–white
        # edge's own scale (Ottosson's C_v), then mapped so the black–cusp edge is 1.
        c_v = t_max * c / (c + L * t_max)
        s = (s0 + t_max) * c_v / (t_max * s0 + t_max * (1 - s0 / s_max) * c_v)
    s = np.where(c <= _GREY_CHROMA, np.float32(0), s)
    s = np.where(np.isfinite(s), s, np.float32(1))
    return np.clip(s, 0, 1).astype(np.float32)


# --- gamut mapping in OKLab ----------------------------------------------------------
# Bringing an OKLab colour back into the working gamut without changing its hue (moved
# here from Light, which uses it; Invert's lightness mode shares it).

GAMUT_KNEE = 0.9            # chroma above this fraction of the maximum (at that lightness and hue) is compressed
GAMUT_TOLERANCE = 0.015     # relative to luminance: OKLab's constant-hue lines bulge out of sRGB
                            # along its blue edge, by up to 1.08 % of luminance (measured)
_CMAX_L, _CMAX_H = 129, 361  # resolution of the max-chroma table (lightness × hue)
_CMAX_TABLE = None


def outside_gamut(rgb: np.ndarray) -> np.ndarray:
    """True where a linear RGB colour is outside the gamut. OKLab's constant-hue lines
    bulge slightly below 0 along sRGB's blue edge; a tolerance proportional to luminance
    absorbs that (and judges near-black colours as strictly as bright ones). The limit
    at 1 is strict."""
    tol = (GAMUT_TOLERANCE * np.clip(rgb @ LUMINANCE_WEIGHTS, 0, 1) + 1e-7)[..., None]
    return ((rgb < -tol) | (rgb > 1 + 1e-4)).any(axis=-1)


def max_chroma(L: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Largest OKLab chroma inside the gamut at lightness L and hue angle h (bisection)."""
    lo, hi = np.zeros_like(L), np.full_like(L, 0.5)
    for _ in range(22):
        mid = (lo + hi) / 2
        inside = ~outside_gamut(oklab_to_rgb(np.stack([L, mid * np.cos(h), mid * np.sin(h)], axis=-1)))
        lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
    return lo


def _max_chroma_table():
    """max_chroma on a lightness × hue grid, for a fast first estimate (cached)."""
    global _CMAX_TABLE
    if _CMAX_TABLE is None:
        L, h = np.meshgrid(np.linspace(0, 1, _CMAX_L, dtype=np.float32),
                           np.linspace(-np.pi, np.pi, _CMAX_H, dtype=np.float32), indexing="ij")
        _CMAX_TABLE = max_chroma(L, h)
    return _CMAX_TABLE


def scale_into_white(rgb: np.ndarray) -> np.ndarray:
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


def compress_chroma(lab: np.ndarray) -> np.ndarray:
    """Soft chroma compression at constant lightness and hue, for colours too saturated
    for the gamut (a channel below 0). Chroma up to GAMUT_KNEE of the maximum available at
    that lightness and hue is kept; above it, chroma rolls smoothly (tanh) towards the
    maximum without reaching it, so gradients that run into the edge stay smooth. The
    maximum comes from a table, refined exactly for colours near the edge (interpolation
    underestimates it at the gamut's sharp corners, the primaries)."""
    from scipy.ndimage import map_coordinates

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
        cmax[near] = max_chroma(L[near], h[near])
    rel = np.divide(c, cmax, out=np.zeros_like(c), where=cmax > 1e-6)
    over = rel > k
    scale = np.ones_like(c)
    scale[over] = (k + (1 - k) * np.tanh((rel[over] - k) / (1 - k))) / rel[over]
    scale[(cmax <= 1e-6) & (c > 0)] = 0  # black or white: no colour fits
    lab = lab.copy()
    lab[..., 1:] *= scale[..., None]
    return lab


def to_rgb_in_gamut(lab: np.ndarray) -> np.ndarray:
    """OKLab -> linear RGB inside the gamut. Hue never changes.

    Too bright: scale down as a whole (keeps saturation). Too saturated: soft chroma
    compression at constant lightness. Then once more for brightness, since giving up
    chroma at constant lightness can lift a channel past 1 near white.
    """
    rgb = scale_into_white(oklab_to_rgb(lab))
    rgb = oklab_to_rgb(compress_chroma(rgb_to_oklab(rgb)))
    return scale_into_white(rgb)
