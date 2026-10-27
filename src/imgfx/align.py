"""Fitting an input of a different size onto the canvas.

The framework fits inputs of another size with "fill" (see pipeline.evaluate); an
algorithm that declares ALIGNS = True receives them unchanged and lines them up
itself, with these common ways. Both inputs are at the same scale, so a
proxy and the full render line up the same way.
"""

from __future__ import annotations

import numpy as np

from imgfx import fields

MODES = ("fill", "fit", "stretch", "center")


def place(arr: np.ndarray, width: int, height: int, mode: str = "fill") -> np.ndarray:
    """Return `arr` fitted to width × height.

    fill:    scale to cover the canvas, keeping proportions, and crop the overflow.
    fit:     scale to fit inside the canvas, keeping proportions; the rest is empty.
    stretch: scale each axis to the canvas.
    center:  no scaling; centred, cropped or padded.

    Empty areas are zero: transparent for rgba, black for rgb, 0 for fields.
    """
    h, w = arr.shape[:2]
    if mode == "stretch":
        return fields.resize(arr, width, height)
    if mode in ("fill", "fit"):
        pick = max if mode == "fill" else min
        s = pick(width / w, height / h)
        arr = fields.resize(arr, max(1, round(w * s)), max(1, round(h * s)))
    elif mode != "center":
        raise ValueError(f"align mode must be one of {list(MODES)}, got {mode!r}")
    return _crop_or_pad(arr, width, height)


def _crop_or_pad(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = arr.shape[:2]
    out = np.zeros((height, width, *arr.shape[2:]), arr.dtype)
    # Offsets of the source inside the canvas (negative: the source is cropped).
    ox, oy = (width - w) // 2, (height - h) // 2
    sx, sy = max(0, -ox), max(0, -oy)
    dx, dy = max(0, ox), max(0, oy)
    cw, ch = min(w - sx, width - dx), min(h - sy, height - dy)
    out[dy:dy + ch, dx:dx + cw] = arr[sy:sy + ch, sx:sx + cw]
    return out
