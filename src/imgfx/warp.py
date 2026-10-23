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
