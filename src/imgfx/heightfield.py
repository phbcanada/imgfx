"""A scalar as a height field: normals, cast shadows and depth darkening (Relight,
Depth Darkening).

Heights are in pixels of the array they come with, rising towards the viewer (a
Depth map's near = 1 is high). Directions follow the algorithms' convention: an
azimuth counter-clockwise on screen from the right, an elevation from the image
plane towards the viewer; in array coordinates (x right, y down, z up out of the
screen) the light vector is (cos e cos a, -cos e sin a, sin e).

`shadows` marches each pixel towards the light through the height field in a Numba
kernel (nogil, on raycast's thread pool), on a copy reduced to about SHADOW_GRID px
on the long side: shadows are soft and depth maps hold little finer detail, so the
proxy and the full render get the same shadows, and the cost doesn't grow with the
canvas. The light is a disc of angular diameter `size`: a pixel is lit by the part
of the disc above the highest horizon it sees along the march (a linear ramp across
the disc), so shadows have penumbrae that widen with distance from the blocker.

`unsharp` is the depth buffer's unsharp mask of Luft, Colditz and Deussen, *Image
Enhancement by Unsharp Masking the Depth Buffer* (SIGGRAPH 2006): the blurred depth
minus the depth, positive where the neighbourhood is nearer (just behind an
occluding edge), negative on the near side of it.
"""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter

from imgfx.raycast import _parallel

SHADOW_GRID = 1000   # long side (px) of the grid shadows are traced on
BLUR_GRID = 1000     # unsharp: large blurs are computed on a copy reduced to about this size


def light_vector(azimuth: float, elevation: float) -> np.ndarray:
    """Unit vector towards the light, in array coordinates (x right, y down, z up)."""
    a, e = np.radians([azimuth, elevation])
    return np.array([np.cos(e) * np.cos(a), -np.cos(e) * np.sin(a), np.sin(e)], np.float32)


def normals(h: np.ndarray) -> np.ndarray:
    """Unit normals (H×W×3, array coordinates, z up) of a height field in pixels."""
    gy, gx = np.gradient(h.astype(np.float32))
    n = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n


def _reduced(a: np.ndarray, grid: int) -> tuple[np.ndarray, float]:
    """`a` shrunk (area filter) so its long side is at most `grid`, and the factor."""
    h, w = a.shape
    f = min(1.0, grid / max(h, w))
    if f >= 1.0:
        return np.ascontiguousarray(a, np.float32), 1.0
    small = cv2.resize(a.astype(np.float32), (max(1, round(w * f)), max(1, round(h * f))),
                       interpolation=cv2.INTER_AREA)
    return small, f


def _enlarged(a: np.ndarray, width: int, height: int) -> np.ndarray:
    if a.shape == (height, width):
        return a
    return cv2.resize(a, (width, height), interpolation=cv2.INTER_LINEAR)


@njit(nogil=True, cache=True, fastmath=True)
def _bilinear(h, x, y):
    H, W = h.shape
    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    fx = x - x0
    fy = y - y0
    x0 = min(max(x0, 0), W - 1)
    y0 = min(max(y0, 0), H - 1)
    x1 = min(x0 + 1, W - 1)
    y1 = min(y0 + 1, H - 1)
    top = h[y0, x0] * (1 - fx) + h[y0, x1] * fx
    bot = h[y1, x0] * (1 - fx) + h[y1, x1] * fx
    return top * (1 - fy) + bot * fy


@njit(nogil=True, cache=True, fastmath=True)
def _shadow_rows(lo, hi, h, out, dx, dy, tan_lo, tan_hi, length, bias, hmax):
    H, W = h.shape
    for i in range(lo, hi):
        y = i // W
        x = i - y * W
        h0 = h[y, x] + bias
        worst = -1e30            # highest horizon seen so far, as a tangent
        t = 1.0
        while t <= length:
            # Nothing can block the disc's lowest ray once it is over the highest point.
            if h0 + t * tan_lo > hmax:
                break
            px = x + dx * t
            py = y + dy * t
            if px < 0 or py < 0 or px > W - 1 or py > H - 1:
                break
            s = (_bilinear(h, px, py) - h0) / t
            if s > worst:
                worst = s
                if worst >= tan_hi:
                    break
            t += 1.0 if t < 16 else t / 16.0
        # Fraction of the light disc above the horizon, linear in the tangent.
        if worst <= tan_lo:
            out[y, x] = 1.0
        elif worst >= tan_hi:
            out[y, x] = 0.0
        else:
            out[y, x] = (tan_hi - worst) / (tan_hi - tan_lo)


def shadows(h: np.ndarray, azimuth: float, elevation: float, length: float, size: float) -> np.ndarray:
    """How much of the light reaches each pixel of the height field `h` (pixels),
    0..1: cast shadows only (surfaces facing away are left to the shading).

    length: how far (pixels of `h`) to look for blockers. size: the light's angular
    diameter in degrees (0 gives hard shadows)."""
    H, W = h.shape
    small, f = _reduced(h * np.float32(1.0), SHADOW_GRID)
    small = np.ascontiguousarray(small * np.float32(f))       # heights in grid pixels too
    a = np.radians(azimuth)
    e_lo = np.radians(max(elevation - size / 2, -89.0))
    e_hi = np.radians(min(elevation + size / 2, 89.9))
    tan_lo, tan_hi = float(np.tan(e_lo)), float(np.tan(e_hi))
    if tan_hi - tan_lo < 1e-4:
        tan_lo = tan_hi - 1e-4
    out = np.empty_like(small)
    _parallel(_shadow_rows, small.size, small, out, float(np.cos(a)), float(-np.sin(a)),
              tan_lo, tan_hi, float(max(length * f, 1.0)), 0.5, float(small.max()))
    return _enlarged(out, W, H).astype(np.float32)


def unsharp(d: np.ndarray, radius: float) -> np.ndarray:
    """Gaussian blur of `d` (sigma `radius` pixels) minus `d`: positive just behind
    edges where the neighbourhood is higher (nearer), negative in front of them."""
    H, W = d.shape
    if radius <= 0.3:
        return np.zeros_like(d, np.float32)
    small, f = _reduced(d, max(BLUR_GRID, round(max(H, W) * 8 / radius)))
    blurred = _enlarged(gaussian_filter(small, radius * f, mode="nearest"), W, H)
    return (blurred - d).astype(np.float32)
