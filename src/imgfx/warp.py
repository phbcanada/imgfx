"""Sampling a stage array at arbitrary positions, for distortions.

`sample` looks up an image or field at float pixel coordinates (pixel centres at
whole numbers, x right, y down) with bilinear interpolation. It uses OpenCV's
`remap`, which is many times faster than `scipy.ndimage.map_coordinates` and gives
the same result (2000 × 2000 rgba in under 10 ms).
"""

from __future__ import annotations

import cv2
import numpy as np

EDGES = ("clamp", "mirror", "wrap")
_BORDERS = {"clamp": cv2.BORDER_REPLICATE, "mirror": cv2.BORDER_REFLECT_101, "wrap": cv2.BORDER_WRAP}
_MAX_CHANNELS = 4  # remap handles at most this many channels at once


def sample(arr: np.ndarray, x: np.ndarray, y: np.ndarray, edges: str = "clamp") -> np.ndarray:
    """`arr` (H×W or H×W×C float) looked up at positions (x, y), each an h×w array.
    Returns an h×w(×C) float32 array. `edges` says what lies beyond the array: the
    nearest edge pixel ("clamp"), a mirror image ("mirror") or the opposite side ("wrap")."""
    if edges not in _BORDERS:
        raise ValueError(f"edges must be one of {list(EDGES)}, got {edges!r}")
    src = np.ascontiguousarray(arr, dtype=np.float32)
    mx = np.ascontiguousarray(x, dtype=np.float32)
    my = np.ascontiguousarray(y, dtype=np.float32)

    def remap(a):
        out = cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=_BORDERS[edges])
        return out.reshape(*mx.shape, *a.shape[2:])  # remap drops a trailing axis of 1

    if src.ndim == 2 or src.shape[2] <= _MAX_CHANNELS:
        return remap(src)
    parts = [remap(np.ascontiguousarray(src[..., c:c + _MAX_CHANNELS]))
             for c in range(0, src.shape[2], _MAX_CHANNELS)]
    return np.concatenate(parts, axis=2)


def grid(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (x, y) of an height × width array, as float32 arrays."""
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    return xs, ys


_FLAT_ROW = 4096  # remap's maps are at most 32767 wide, so flat lookups are folded into rows


def _sample_flat(arr: np.ndarray, x: np.ndarray, y: np.ndarray, edges: str) -> np.ndarray:
    """`sample` at 1-D positions (any length): returns n(×C)."""
    n = x.size
    rows = max(1, -(-n // _FLAT_ROW))
    pad = rows * _FLAT_ROW - n
    fx = np.pad(x.astype(np.float32, copy=False), (0, pad)).reshape(rows, _FLAT_ROW)
    fy = np.pad(y.astype(np.float32, copy=False), (0, pad)).reshape(rows, _FLAT_ROW)
    out = sample(arr, fx, fy, edges)
    return out.reshape(rows * _FLAT_ROW, *out.shape[2:])[:n]


class Pyramid:
    """An array and successively halved copies of it (`cv2.pyrDown`), for lookups that
    shrink the source a lot: `sample` blends the two levels whose pixel size brackets
    each position's footprint, so a lookup minifying 16 × averages instead of picking
    one pixel in 256 (no shimmering). Levels are built as they are first needed.

    The footprint is the size, in pixels of the original array, that one output pixel
    covers. Footprints of 1 or less read the original array only, exactly as `sample`."""

    def __init__(self, arr: np.ndarray, edges: str = "clamp"):
        if edges not in _BORDERS:
            raise ValueError(f"edges must be one of {list(EDGES)}, got {edges!r}")
        self.edges = edges
        self.levels = [np.ascontiguousarray(arr, dtype=np.float32)]

    def level(self, k: int) -> np.ndarray:
        while len(self.levels) <= k:
            prev = self.levels[-1]
            if min(prev.shape[:2]) < 2:
                return self.levels[-1]
            if prev.ndim == 3 and prev.shape[2] > _MAX_CHANNELS:
                parts = [cv2.pyrDown(np.ascontiguousarray(prev[..., c:c + _MAX_CHANNELS]), borderType=_BORDERS[self.edges])
                         for c in range(0, prev.shape[2], _MAX_CHANNELS)]
                parts = [p if p.ndim == 3 else p[..., None] for p in parts]
                down = np.concatenate(parts, axis=2)
            else:
                down = cv2.pyrDown(prev, borderType=_BORDERS[self.edges])
                if prev.ndim == 3 and down.ndim == 2:
                    down = down[..., None]
            self.levels.append(down)
        return self.levels[k]

    def _at(self, k: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        lev = self.level(k)
        h0, w0 = self.levels[0].shape[:2]
        fx, fy = lev.shape[1] / w0, lev.shape[0] / h0
        return _sample_flat(lev, (x + 0.5) * fx - 0.5, (y + 0.5) * fy - 0.5, self.edges)

    def sample(self, x: np.ndarray, y: np.ndarray, footprint: np.ndarray | float) -> np.ndarray:
        """The array at positions (x, y) (any shape, as `sample`), each averaged over
        about `footprint` pixels. Returns x.shape(×C) float32."""
        shape = np.shape(x)
        x = np.ravel(x).astype(np.float32, copy=False)
        y = np.ravel(y).astype(np.float32, copy=False)
        fp = np.broadcast_to(np.asarray(footprint, np.float32), shape).ravel()
        lev = np.log2(np.maximum(fp, 1.0))
        lo = np.floor(lev).astype(np.int32)
        frac = (lev - lo).astype(np.float32)
        base = self.levels[0]
        out = np.empty((x.size, *base.shape[2:]), np.float32)
        for k in np.unique(lo):
            sel = np.flatnonzero(lo == k)
            a = self._at(int(k), x[sel], y[sel])
            f = frac[sel]
            blend = f > 1e-4
            if blend.any():
                b = self._at(int(k) + 1, x[sel[blend]], y[sel[blend]])
                fb = f[blend].reshape(-1, *([1] * (a.ndim - 1)))
                a[blend] = a[blend] * (1 - fb) + b * fb
            out[sel] = a
        return out.reshape(*shape, *base.shape[2:])


def sample_filtered(arr: np.ndarray, x: np.ndarray, y: np.ndarray, footprint, edges: str = "clamp") -> np.ndarray:
    """`sample`, averaged over each position's footprint (see `Pyramid`). For repeated
    lookups in the same array, keep a `Pyramid` instead."""
    return Pyramid(arr, edges).sample(x, y, footprint)
