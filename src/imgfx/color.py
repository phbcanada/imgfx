"""Color math: transfer curves, working-space matrices, luminance.

The working space is linear ProPhoto RGB (ROMM primaries, D50 white).
Every source is converted into it on load; the display and 8-bit exports
convert out of it to sRGB.
"""

from __future__ import annotations

import numpy as np

WORKING_SPACE = "linear ProPhoto RGB (D50)"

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

_srgb_to_prophoto = np.linalg.inv(_PROPHOTO_TO_XYZ_D50) @ bradford(D65, D50) @ _SRGB_TO_XYZ_D65
SRGB_TO_PROPHOTO = _srgb_to_prophoto.astype(np.float32)
PROPHOTO_TO_SRGB = np.linalg.inv(_srgb_to_prophoto).astype(np.float32)

# Luminance (Y) weights for the working space.
LUMINANCE_WEIGHTS = _PROPHOTO_TO_XYZ_D50[1].astype(np.float32)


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
_prophoto_to_lms = _OKLAB_M1 @ bradford(D50, D65) @ _PROPHOTO_TO_XYZ_D50
# Scale so ProPhoto white (1, 1, 1) lands exactly on L = 1, a = b = 0.
_prophoto_to_lms = _prophoto_to_lms / (_prophoto_to_lms @ np.ones(3))[:, None]
PROPHOTO_TO_LMS = _prophoto_to_lms.astype(np.float32)
LMS_TO_PROPHOTO = np.linalg.inv(_prophoto_to_lms).astype(np.float32)
LMS_TO_OKLAB = _OKLAB_M2.astype(np.float32)
OKLAB_TO_LMS = np.linalg.inv(_OKLAB_M2).astype(np.float32)


def prophoto_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Linear ProPhoto RGB (...×3) -> OKLab (...×3). Out-of-gamut values are allowed."""
    m1, m2 = PROPHOTO_TO_LMS.T, LMS_TO_OKLAB.T
    return apply_in_strips(lambda block: np.cbrt(block @ m1) @ m2, rgb)


def oklab_to_prophoto(lab: np.ndarray) -> np.ndarray:
    """OKLab (...×3) -> linear ProPhoto RGB (...×3)."""
    m1, m2 = OKLAB_TO_LMS.T, LMS_TO_PROPHOTO.T
    return apply_in_strips(lambda block: ((block @ m1) ** 3) @ m2, lab)
