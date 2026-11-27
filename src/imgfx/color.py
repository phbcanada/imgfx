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


# --- Okhsl saturation --------------------------------------------------------------
# Björn Ottosson's Okhsl (https://bottosson.github.io/posts/colorpicker/, MIT licence),
# reimplemented here, vectorised: saturation 0 for greys and 1 on the edge of the sRGB
# gamut at that lightness and hue, spaced so equal steps look roughly equally different.
# The gamut-edge approximations (polynomial fits plus one Halley step) are his.

_K_L = (0.3963377774, 0.2158037573)   # OKLab (a, b) -> l', m', s' (the cube roots of LMS)
_K_M = (-0.1055613458, -0.0638541728)
_K_S = (-0.0894841775, -1.2914855480)
_RGB_ROWS = np.array(dtype=np.float32, object=[[4.0767416621, -3.3077115913, 0.2309699292],     # LMS -> linear r, g, b
                      [-1.2684380046, 2.6097574011, -0.3413193965],
                      [-0.0041960863, -0.7034186147, 1.7076147010]])


def _ok_max_saturation(a, b):
    """Largest S = C / L inside the gamut for the unit hue direction (a, b)."""
    red = -1.88170328 * a - 0.80936493 * b > 1
    green = ~red & (1.81444104 * a - 1.19445276 * b > 1)
    pick = lambda r, g, bl: np.where(red, np.float32(r), np.where(green, np.float32(g), np.float32(bl)))
    k0 = pick(1.19086277, 0.73956515, 1.35733652)
    k1 = pick(1.76576728, -0.45954404, -0.00915799)
    k2 = pick(0.59662641, 0.08285427, -1.15130210)
    k3 = pick(0.75515197, 0.12541070, -0.50559606)
    k4 = pick(0.56771245, 0.14503204, 0.00692167)
    w = [pick(*_RGB_ROWS[:, j]) for j in range(3)]   # the row of the channel that hits 0
    s = k0 + k1 * a + k2 * b + k3 * a * a + k4 * a * b
    kl, km, ks = (k[0] * a + k[1] * b for k in (_K_L, _K_M, _K_S))
    l_, m_, s_ = 1 + s * kl, 1 + s * km, 1 + s * ks
    f = w[0] * l_ ** 3 + w[1] * m_ ** 3 + w[2] * s_ ** 3
    f1 = w[0] * 3 * kl * l_ ** 2 + w[1] * 3 * km * m_ ** 2 + w[2] * 3 * ks * s_ ** 2
    f2 = w[0] * 6 * kl * kl * l_ + w[1] * 6 * km * km * m_ + w[2] * 6 * ks * ks * s_
    return s - f * f1 / (f1 * f1 - 0.5 * f * f2)


def _ok_max_chroma(L, a, b):
    """(largest chroma at lightness L and unit hue (a, b), the cusp's L, the cusp's C)."""
    s_cusp = _ok_max_saturation(a, b)
    lms = np.stack([(1 + s_cusp * (k[0] * a + k[1] * b)) ** 3 for k in (_K_L, _K_M, _K_S)], axis=-1)
    rgb_max = (lms @ _RGB_ROWS.T).max(axis=-1)
    l_cusp = np.cbrt(1 / rgb_max)
    c_cusp = l_cusp * s_cusp
    lower = L <= l_cusp
    t_low = c_cusp * L / l_cusp
    # Above the cusp: a straight estimate towards white, then one Halley step on each channel.
    t = c_cusp * (L - 1) / (l_cusp - 1)
    kl, km, ks = (k[0] * a + k[1] * b for k in (_K_L, _K_M, _K_S))
    l_, m_, s_ = L + t * kl, L + t * km, L + t * ks
    lms = np.stack([l_ ** 3, m_ ** 3, s_ ** 3], axis=-1)
    d1 = np.stack([3 * kl * l_ ** 2, 3 * km * m_ ** 2, 3 * ks * s_ ** 2], axis=-1)
    d2 = np.stack([6 * kl * kl * l_, 6 * km * km * m_, 6 * ks * ks * s_], axis=-1)
    step = np.full(np.shape(L), np.inf, np.float32)
    for row in _RGB_ROWS:
        r, r1, r2 = lms @ row - 1, d1 @ row, d2 @ row
        u = r1 / (r1 * r1 - 0.5 * r * r2)
        step = np.minimum(step, np.where(u >= 0, -r * u, np.inf))
    t_high = t + np.where(np.isfinite(step), step, 0)
    return np.where(lower, t_low, t_high), l_cusp, c_cusp


_GREY_CHROMA = 1e-6  # float32 OKLab gives greys a chroma of up to about 6e-8


def okhsl_saturation(lab: np.ndarray) -> np.ndarray:
    """Okhsl saturation (0..1) of OKLab colours (...×3): 0 for greys, 1 on the edge of the
    sRGB gamut at the colour's lightness and hue. Colours beyond the gamut (scene-referred
    or very saturated sources), and anything at L ≤ 0 or ≥ 1 with colour, count as 1.
    As in HSL, a colour close to white or black can be fully saturated (1, 0.99, 0.99 is
    on the gamut edge). Okhsl approximates the edge below the cusp by a straight line from
    black, so dark blues on the edge come out at about 0.98."""
    lab = np.asarray(lab, np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    c = np.hypot(a, b)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ua = np.where(c > 1e-9, a / c, np.float32(1))
        ub = np.where(c > 1e-9, b / c, np.float32(0))
        Lc = np.clip(L, 1e-6, 1 - 1e-6)
        c_max, l_cusp, c_cusp = _ok_max_chroma(Lc, ua, ub)
        st_max_s, st_max_t = c_cusp / l_cusp, c_cusp / (1 - l_cusp)
        k = c_max / np.minimum(Lc * st_max_s, (1 - Lc) * st_max_t)
        mid_s = 0.11516993 + 1 / (7.44778970 + 4.15901240 * ub + ua * (-2.19557347 + 1.75198401 * ub + ua * (
            -2.13704948 - 10.02301043 * ub + ua * (-4.24894561 + 5.38770819 * ub + 4.69891013 * ua))))
        mid_t = 0.11239642 + 1 / (1.61320320 - 0.68124379 * ub + ua * (0.40370612 + 0.90148123 * ub + ua * (
            -0.27087943 + 0.61223990 * ub + ua * (0.00299215 - 0.45399568 * ub - 0.14661872 * ua))))
        ca, cb = Lc * mid_s, (1 - Lc) * mid_t
        c_mid = 0.9 * k * np.sqrt(np.sqrt(1 / (1 / ca ** 4 + 1 / cb ** 4)))
        ca, cb = Lc * 0.4, (1 - Lc) * 0.8
        c_0 = np.sqrt(1 / (1 / ca ** 2 + 1 / cb ** 2))
        mid = 0.8
        k1 = mid * c_0
        s_low = mid * c / (k1 + (1 - k1 / c_mid) * c)
        k1 = (1 - mid) * c_mid ** 2 / (mid * mid * c_0)
        d = c - c_mid
        s_high = mid + (1 - mid) * d / (k1 + (1 - k1 / (c_max - c_mid)) * d)
        s = np.where(c < c_mid, s_low, np.where(c >= c_max, np.float32(1), s_high))
    s = np.where(c <= _GREY_CHROMA, np.float32(0), s)
    s = np.where(np.isfinite(s), s, np.float32(1))
    return np.clip(s, 0, 1).astype(np.float32)
