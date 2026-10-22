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
