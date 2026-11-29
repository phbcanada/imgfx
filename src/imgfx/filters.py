"""Shared filters for algorithms.

`edge_aware_base` is the fast guided filter used for local tone adjustments: a smooth
version of a plane (e.g. lightness) that keeps strong edges, computed on a fixed-size
grid so a proxy and the full render get the same result.

`edge_strength` is the lightness-gradient edge measure shared by Edges and Edge Colors,
and `threshold_edges` their Threshold.
`structure_tensor` and `orientation` measure the direction of edges (Edge Flow);
`weighted_gaussian` averages without letting transparent pixels leak into neighbours.
`label_means` and `label_geometry` measure each segment of a labels array.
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

# Variance (pixels²) that the discrete gradient adds to the Gaussian blur: Sobel's
# [1, 2, 1] smoothing. Ignoring it made edges up to 45 % weaker at small blurs, i.e. in
# proxies of large images, so previews showed fewer edges than full renders.
GRADIENT_VARIANCE = 0.5


def edge_normaliser(blur: float) -> float:
    """The factor that turns a per-pixel slope, measured after a Gaussian blur of `blur`
    (sigma, pixels at the current scale, at least MIN_EDGE_SIGMA) and a Sobel gradient,
    back into the height of the step that caused it. A step of height h blurred by an
    effective sigma s has a peak slope of h / (sqrt(2 pi) s); s includes the gradient's
    own smoothing, so a step reads within a few percent of h at every blur and scale."""
    sigma = max(blur, MIN_EDGE_SIGMA)
    return float(np.sqrt(2 * np.pi * (sigma * sigma + GRADIENT_VARIANCE)))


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
    out = np.hypot(gx, gy) * np.float32(edge_normaliser(sigma) * strength)
    np.clip(out, 0, 1, out=out)
    if alpha is not None:
        out *= alpha
    return out.astype(np.float32)



THRESHOLD_FADE = 0.8  # edges fade out between this fraction of the threshold and the threshold


def threshold_edges(edges: np.ndarray, threshold: float) -> np.ndarray:
    """Keep edges at least `threshold` strong, at their own strength; weaker ones are
    removed. Rather than a hard cut (a jagged step from 0 to the threshold), strengths
    fade out between THRESHOLD_FADE × threshold and the threshold."""
    if threshold <= 0:
        return edges
    t = np.clip((edges - np.float32(THRESHOLD_FADE * threshold)) / np.float32((1 - THRESHOLD_FADE) * threshold), 0, 1)
    return (edges * (t * t * (3 - 2 * t))).astype(np.float32)

def weighted_gaussian(x: np.ndarray, weight: np.ndarray | None, sigma: float) -> np.ndarray:
    """Gaussian blur of `x` (H×W or H×W×C) as a weighted average: pixels with weight 0
    (e.g. alpha 0) don't pull their neighbours towards their value. Plain blur if
    `weight` is None. Where every weight in reach is 0 the result is 0."""
    if weight is None:
        return gaussian_filter(x, (sigma, sigma) + (0,) * (x.ndim - 2))
    w = gaussian_filter(weight.astype(np.float32), sigma)
    w = w[..., None] if x.ndim == 3 else w
    xw = x * (weight[..., None] if x.ndim == 3 else weight)
    num = gaussian_filter(xw, (sigma, sigma) + (0,) * (x.ndim - 2))
    return np.divide(num, w, out=np.zeros_like(num), where=w > 1e-6)


def structure_tensor(
    plane: np.ndarray, blur: float, smooth: float, weight: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The smoothed structure tensor (Jxx, Jxy, Jyy) of a plane such as lightness.

    Gradients are taken after a Gaussian blur of `blur` (sigma, pixels at the current
    scale), as per-pixel slopes; their products are averaged over a Gaussian of
    `smooth`, weighted by `weight` if given. The largest eigenvector is the dominant
    gradient direction, so edges run along the smallest one. See `orientation`."""
    p = gaussian_filter(plane, max(blur, MIN_EDGE_SIGMA))
    gx, gy = sobel(p, axis=1) / 8, sobel(p, axis=0) / 8
    s = max(smooth, 0.5)
    return (weighted_gaussian(gx * gx, weight, s), weighted_gaussian(gx * gy, weight, s),
            weighted_gaussian(gy * gy, weight, s))


def orientation(jxx: np.ndarray, jxy: np.ndarray, jyy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From a structure tensor: (angle, coherence, energy).

    `angle` is the dominant gradient direction in radians, in (-pi/2, pi/2] (an axis,
    so it has no sign; edges run at angle + pi/2), in screen coordinates (y down).
    `coherence` is ((l1 - l2) / (l1 + l2))**2 in 0..1: 1 for a clean straight edge, 0
    where every direction is alike. `energy` is sqrt(l1 + l2), the RMS slope."""
    angle = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    trace = jxx + jyy
    diff = np.sqrt((jxx - jyy) ** 2 + 4 * jxy * jxy)
    coherence = np.divide(diff, trace, out=np.zeros_like(trace), where=trace > 1e-12) ** 2
    return angle.astype(np.float32), np.clip(coherence, 0, 1).astype(np.float32), np.sqrt(np.maximum(trace, 0))


def label_means(values: np.ndarray, labels: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """The (weighted) mean of `values` (H×W or H×W×C) over each label: an array indexed
    by label id, of shape (max id + 1,) or (max id + 1, C). Ids with no pixels, or no
    weight, get 0."""
    ids = labels.ravel()
    n = int(ids.max()) + 1 if ids.size else 1
    w = None if weight is None else weight.ravel().astype(np.float64)
    total = np.bincount(ids, w, minlength=n)
    flat = values.reshape(ids.size, -1).astype(np.float64)
    if w is not None:
        flat = flat * w[:, None]
    sums = np.stack([np.bincount(ids, flat[:, c], minlength=n) for c in range(flat.shape[1])], axis=1)
    means = np.divide(sums, total[:, None], out=np.zeros_like(sums), where=total[:, None] > 0)
    return (means[:, 0] if values.ndim == 2 else means).astype(np.float32)


_ROWS = 512


def label_geometry(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(area, cx, cy) per label id: pixel count and centroid (pixel coordinates, x
    right, y down), as arrays indexed by id. Ids with no pixels get area 0."""
    h, w = labels.shape
    n = int(labels.max()) + 1 if labels.size else 1
    area, sx, sy = np.zeros(n), np.zeros(n), np.zeros(n)
    xs = np.arange(w, dtype=np.float64)
    for r0 in range(0, h, _ROWS):  # in strips, to keep coordinate arrays small at full resolution
        strip = labels[r0:r0 + _ROWS]
        ids = strip.ravel()
        rows = strip.shape[0]
        area += np.bincount(ids, minlength=n)
        sx += np.bincount(ids, np.tile(xs, rows), minlength=n)
        sy += np.bincount(ids, np.repeat(np.arange(r0, r0 + rows, dtype=np.float64), w), minlength=n)
    cx = np.divide(sx, area, out=np.zeros(n), where=area > 0)
    cy = np.divide(sy, area, out=np.zeros(n), where=area > 0)
    return area, cx, cy
