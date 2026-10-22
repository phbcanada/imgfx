"""Shared filters for algorithms.

`edge_aware_base` is the fast guided filter used for local tone adjustments: a smooth
version of a plane (e.g. lightness) that keeps strong edges, computed on a fixed-size
grid so a proxy and the full render get the same result.

`edge_strength` is the lightness-gradient edge measure shared by Edges and Edge Colors.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter, median_filter, sobel, uniform_filter

from imgfx.color import rgb_to_oklab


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


MIN_EDGE_SIGMA = 0.5  # pixels at the current scale; below this the blur would do nothing


def unpremultiply(image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """An rgb or rgba image's straight colour and its alpha (None for rgb).
    Fully transparent pixels get colour 0."""
    rgb = image[..., :3]
    if image.shape[2] != 4:
        return rgb, None
    alpha = image[..., 3]
    return np.divide(rgb, alpha[..., None], out=np.zeros_like(rgb), where=alpha[..., None] > 0), alpha


def edge_strength(rgb: np.ndarray, alpha: np.ndarray | None, blur: float, strength: float) -> np.ndarray:
    """Edge strength in 0–1 from the gradient of OKLab lightness, blurred by `blur`
    (sigma in pixels at the current scale) and normalised so a full black-to-white step
    reaches 1 at strength 1 at every resolution (see algorithms/edges.py). `rgb` is
    straight (unpremultiplied) colour; the result is multiplied by `alpha` if given."""
    lightness = rgb_to_oklab(np.maximum(rgb, 0))[..., 0]
    sigma = max(blur, MIN_EDGE_SIGMA)
    smooth = gaussian_filter(lightness, sigma)
    # Sobel is 8 × the central difference across 3 rows: divide by 8 for a per-pixel slope.
    gx, gy = sobel(smooth, axis=1) / 8, sobel(smooth, axis=0) / 8
    out = np.hypot(gx, gy) * np.float32(np.sqrt(2 * np.pi) * sigma * strength)
    np.clip(out, 0, 1, out=out)
    if alpha is not None:
        out *= alpha
    return out.astype(np.float32)
