"""Shared filters for algorithms.

`edge_aware_base` is the fast guided filter used for local tone adjustments: a smooth
version of a plane (e.g. lightness) that keeps strong edges, computed on a fixed-size
grid so a proxy and the full render get the same result.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import affine_transform, median_filter, uniform_filter


def edge_aware_base(
    x: np.ndarray,
    eps: float,
    radius: float = 0.015,
    grid: int = 1000,
    weight: np.ndarray | None = None,
) -> np.ndarray:
    """Edge-preserving smooth version of the plane `x` (a fast self-guided filter).

    The guided-filter coefficients are computed on a grid of about `grid` px on the
    long side (block means, then a 3×3 median so lines thinner than ~0.15 % of the long
    side count as detail), upsampled, and applied to the full-resolution `x`, so region
    edges stay sharp.

    eps:    edges with a contrast above about sqrt(eps), in the units of `x`, are kept.
    radius: neighbourhood radius as a fraction of the long side.
    weight: optional per-pixel weight (e.g. alpha); weight-0 pixels don't contribute.
    """
    step = max(1, round(max(x.shape) / grid))
    small, w = _block_mean(x, weight, step)
    if w is not None:
        # Fill weight-0 cells from their neighbours so the median doesn't pull them in.
        norm = uniform_filter(w, 3)
        fill = np.divide(uniform_filter(small * w, 3), norm, out=np.zeros_like(small), where=norm > 1e-6)
        small = np.where(w > 0, small, fill)
    small = median_filter(small, size=3, mode="reflect")
    r = max(1, round(radius * max(small.shape)))
    a, b = _guided_coeffs(small, r, eps, w)
    return _upsample(a, step, x.shape) * x + _upsample(b, step, x.shape)


def _block_mean(x, weight, step):
    """Mean of each step×step block (weighted if `weight`), padding edges by repetition."""
    x = x.astype(np.float32, copy=False)
    if step == 1:
        return x, weight
    h, w = x.shape
    ph, pw = -h % step, -w % step

    def blocks(a):
        a = np.pad(a, ((0, ph), (0, pw)), mode="edge")
        return a.reshape(a.shape[0] // step, step, a.shape[1] // step, step).mean(axis=(1, 3), dtype=np.float32)

    if weight is None:
        return blocks(x), None
    wm = blocks(weight)
    return np.divide(blocks(x * weight), wm, out=np.zeros_like(wm), where=wm > 1e-6), wm


def _upsample(x, step, shape):
    """Bilinear upsampling of a block-mean grid back to `shape` (pixel centres aligned)."""
    if step == 1:
        return x
    return affine_transform(
        x, [1 / step, 1 / step], offset=0.5 / step - 0.5, output_shape=shape, order=1, mode="nearest"
    ).astype(np.float32)


def _guided_coeffs(p, radius, eps, weight=None):
    """Self-guided filter (He et al.) coefficients: the filtered image is a·p + b."""
    size = 2 * radius + 1
    if weight is None:
        def box(v):
            return uniform_filter(v, size, mode="reflect")
    else:
        norm = np.maximum(uniform_filter(weight, size, mode="reflect"), np.float32(1e-6))

        def box(v):
            return uniform_filter(v * weight, size, mode="reflect") / norm
    mean = box(p)
    var = np.maximum(box(p * p) - mean * mean, 0)
    a = var / (var + np.float32(eps))
    b = mean - a * mean
    return box(a), box(b)
