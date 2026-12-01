"""Kuwahara: anisotropic Kuwahara filter, flat painterly areas with crisp, flowing edges.

After Kyprianidis, Kang and Döllner, "Image and Video Abstraction by Anisotropic
Kuwahara Filtering" (2009), reimplemented from the paper. Around each pixel, an
ellipse of Radius is divided into 8 overlapping sectors. Each sector's mean colour
and its spread (standard deviation) are measured, and the pixel becomes the mean of
the sectors weighted towards the most uniform ones (weight 1 / (1 + spread /
0.01)^Sharpness), so areas flatten while edges, which always leave some sector on
one side, stay sharp. The ellipse follows the image's structure: its long axis
runs along the edges and is longer (and the short axis shorter) where the
structure is clearly directional, by up to 1 + Elongation times (Elongation 0 is a
round, classic generalised Kuwahara filter). Directions come from the structure
tensor of OKLab lightness, averaged over Smooth. Passes repeats the filter for a
flatter, more painted look.

Colours are averaged in OKLab, so spreads are perceptual. Alpha is kept: colour is
averaged weighted by alpha, so transparent pixels don't bleed into their neighbours.

Resolution: Radius and Smooth are spatial, and directions are measured after a fixed
blur of 2 px at 4000 px (the finest a default proxy shows). The ellipse is sampled at about a hundred
fixed points, from a copy of the image pre-blurred to the point spacing, so the cost
per pixel doesn't grow with Radius and proxy and full render show the same result
(the full render with finer texture inside the strokes).
"""

import cv2
import numpy as np

from imgfx import warp
from imgfx.color import oklab_to_rgb, rgb_to_oklab
from imgfx.filters import orientation, structure_tensor, unpremultiply
from imgfx.pipeline import REFERENCE_LONG_SIDE

NAME = "Kuwahara"
CATEGORY = "Finishing"
DESCRIPTION = "Anisotropic Kuwahara filter: flat painterly areas with crisp edges that follow the image's flow."
INPUTS = {"image": "image"}
OUTPUT = "same"
PARAMS = {
    "radius":     {"type": "float", "default": 10.0, "min": 1.0, "max": 200.0, "step": 0.5, "spatial": True,
                   "label": "Radius (px)"},
    "sharpness":  {"type": "float", "default": 8.0, "min": 1.0, "max": 16.0, "step": 0.5},
    "elongation": {"type": "float", "default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05},
    "smooth":     {"type": "float", "default": 8.0, "min": 0.5, "max": 100.0, "step": 0.5, "spatial": True,
                   "label": "Smooth (px)"},
    "passes":     {"type": "int", "default": 1, "min": 1, "max": 4},
}

_SECTORS = 8
_GRADIENT_BLUR = 2.0  # px at 4000 px, before the structure tensor's gradients
_RINGS = 3
_SPREAD_UNIT = 0.01     # OKLab spread that counts as "1" in the sector weights
_CHUNK_PIXELS = 1 << 20  # pixels per chunk, bounding the per-sector accumulators


def _layout():
    """Fixed sample points on the unit disc: (u, v, [(sector, weight), ...]).

    Rings of equal width, with points in proportion to their area; each point's
    weight is a radial Gaussian (sigma 0.5) times smooth sector windows
    cos²(N/4 · angle difference), which sum to 1 over the sectors at every angle."""
    points = []
    for j in range(1, _RINGS + 1):
        rho = (j - 0.5) / _RINGS
        n = 6 * (2 * j - 1)
        radial = np.exp(-0.5 * (rho / 0.5) ** 2)
        for k in range(n):
            phi = (k + 0.5 * (j % 2)) * 2 * np.pi / n
            shares = []
            for i in range(_SECTORS):
                d = (phi - i * 2 * np.pi / _SECTORS + np.pi) % (2 * np.pi) - np.pi
                if abs(d) < 2 * np.pi / _SECTORS:
                    shares.append((i, float(radial * np.cos(d * _SECTORS / 4) ** 2)))
            points.append((rho * np.cos(phi), rho * np.sin(phi), shares))
    return points


_POINTS = _layout()


def _filter(lab, alpha, radius, sharpness, elongation, smooth, gradient_blur):
    """One pass on OKLab colour `lab` (H×W×3), weighted by `alpha` (or None)."""
    h, w = lab.shape[:2]
    jxx, jxy, jyy = structure_tensor(lab[..., 0], gradient_blur, smooth, alpha)
    angle, coherence, _ = orientation(jxx, jxy, jyy)
    a = 1 + np.float32(elongation) * np.sqrt(coherence)
    gx, gy = np.cos(angle), np.sin(angle)          # across the edges: the short axis
    major_x, major_y = -gy * (radius * a), gx * (radius * a)
    minor_x, minor_y = gx * (radius / a), gy * (radius / a)

    # Sums to sample: colour and its square, weighted by alpha, and alpha itself;
    # pre-blurred to about the spacing of the sample points.
    planes = [lab, lab * lab] if alpha is None else [lab * alpha[..., None], lab * lab * alpha[..., None], alpha[..., None]]
    stack = np.concatenate(planes, axis=2).astype(np.float32)
    sigma = 0.4 * radius / _RINGS
    if sigma > 0.5:
        stack = cv2.GaussianBlur(stack, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
        stack = stack.reshape(h, w, -1)
    # OpenCV's remap and arithmetic (multithreaded) take at most 4 channels at once.
    parts = [np.ascontiguousarray(stack[..., c:c + 4]) for c in range(0, stack.shape[2], 4)]
    totals = np.zeros(_SECTORS, np.float32)
    for _, _, shares in _POINTS:
        for i, s in shares:
            totals[i] += s

    out = np.empty((h, w, 3), np.float32)
    rows = max(1, _CHUNK_PIXELS // w)
    for r0 in range(0, h, rows):
        r1 = min(h, r0 + rows)
        xs, ys = warp.grid(r1 - r0, w)
        ys += r0
        accs = [np.zeros((_SECTORS, r1 - r0, w, p.shape[2]), np.float32) for p in parts]
        mx, my, nx, ny = (np.ascontiguousarray(m[r0:r1]) for m in (major_x, major_y, minor_x, minor_y))
        px, py = np.empty_like(xs), np.empty_like(xs)
        for u, v, shares in _POINTS:
            cv2.scaleAdd(nx, v, cv2.scaleAdd(mx, u, xs), dst=px)
            cv2.scaleAdd(ny, v, cv2.scaleAdd(my, u, ys), dst=py)
            for part, acc in zip(parts, accs):
                s = cv2.remap(part, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                s = s.reshape(acc.shape[1:])
                for i, wt in shares:
                    cv2.scaleAdd(s, wt, acc[i], dst=acc[i])
        acc = np.concatenate(accs, axis=3)
        # Per sector: mean and spread; weights 1 / (1 + (spread / unit)^q), taken in
        # the log domain relative to the most uniform sector, so they never underflow.
        means, logw = [], []
        for i in range(_SECTORS):
            wsum = totals[i] if alpha is None else np.maximum(acc[i][..., 6:7], 1e-6)
            mean = acc[i][..., :3] / wsum
            spread = np.sqrt(np.maximum(acc[i][..., 3:6] / wsum - mean * mean, 0).sum(axis=2))
            lw = -np.float32(sharpness) * np.log1p(spread / np.float32(_SPREAD_UNIT))
            if alpha is not None:
                lw = np.where(acc[i][..., 6] > 1e-6 * totals[i], lw, -np.inf)
            means.append(mean)
            logw.append(lw)
        logw = np.stack(logw)
        top = logw.max(axis=0)
        weight = np.exp(logw - np.where(np.isfinite(top), top, 0))
        den = weight.sum(axis=0)
        num = np.einsum("shw,shwc->hwc", weight, np.stack(means))
        out[r0:r1] = np.divide(num, den[..., None], out=np.zeros_like(num), where=den[..., None] > 0)
    return out


def run(image, radius, sharpness, elongation, smooth, passes, ctx):
    rgb, alpha = unpremultiply(image)
    lab = rgb_to_oklab(np.maximum(rgb, 0))
    # Gradients after a blur of _GRADIENT_BLUR px at 4000 px, so proxy and full render
    # measure directions on the same structure.
    gradient_blur = _GRADIENT_BLUR * max(ctx.width, ctx.height) / REFERENCE_LONG_SIDE
    for _ in range(passes):
        lab = _filter(lab, alpha, max(radius, 0.5), sharpness, elongation, smooth, gradient_blur)
    result = np.empty(image.shape, np.float32)
    result[..., :3] = oklab_to_rgb(lab)
    if alpha is not None:
        result[..., :3] *= alpha[..., None]
        result[..., 3] = image[..., 3]
    return result
