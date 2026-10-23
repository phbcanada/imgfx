"""Refract: look at the image through a sheet of glass whose surface is a height field.

The glass surface rises Height pixels where the Surface field is 1 (negative values
make dents), above a flat base Depth pixels above the image. A ray coming straight down
from the viewer is bent by Snell's law at the surface (index of refraction IOR, air
above) and travels on to the image, so each output pixel shows the image where that
ray lands: bumps act as magnifying lenses, dents as diminishing ones.

The surface slope is height in pixels over distance in pixels, both at the current
scale, so it is the same at every scale; the ray's travel (Depth plus the local
height) is in pixels too, so proxy and full render bend light alike. Smooth blurs
the field first (all three are spatial).

Dispersion gives red a lower and blue a higher index than IOR, splitting colours
at slopes (chromatic aberration). Premultiplied colour and alpha are sampled
together; with dispersion each colour channel comes from its own sample, is
unpremultiplied by that sample's alpha and premultiplied again by the green
sample's alpha, which becomes the result's alpha.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from imgfx import warp
from imgfx.align import place

NAME = "Refract"
CATEGORY = "Distort"
DESCRIPTION = "Look through glass whose surface is a height field: bumps magnify, dents shrink."
INPUTS = {"image": "image", "surface": "scalar"}
OUTPUT = "same"
PARAMS = {
    "height":     {"type": "float", "default": 40.0, "min": -1000.0, "max": 1000.0, "step": 1.0, "spatial": True,
                   "label": "Height (px)"},
    "depth":      {"type": "float", "default": 100.0, "min": 0.0, "max": 5000.0, "step": 1.0, "spatial": True,
                   "label": "Depth (px)"},
    "ior":        {"type": "float", "default": 1.5, "min": 1.0, "max": 3.0, "step": 0.01, "label": "IOR"},
    "dispersion": {"type": "float", "default": 0.0, "min": 0.0, "max": 0.2, "step": 0.005},
    "smooth":     {"type": "float", "default": 2.0, "min": 0.0, "max": 200.0, "step": 0.5, "spatial": True,
                   "label": "Smooth (px)"},
    "edges":      {"type": "enum", "default": "clamp", "options": list(warp.EDGES)},
}


def _offsets(nx, ny, nz, travel, ior):
    """Where a vertical ray through the surface with unit normal n lands, relative to
    where it entered: Snell's law in vector form, eta = 1 / ior."""
    eta = np.float32(1 / ior)
    k = np.sqrt(np.maximum(1 - eta * eta * (1 - nz * nz), 0))
    # t = eta * d + (eta * cos_i - k) * n, with d = (0, 0, -1) and cos_i = nz.
    f = eta * nz - k
    tx, ty, tz = f * nx, f * ny, -eta + f * nz
    s = travel / np.maximum(-tz, 1e-6)
    return tx * s, ty * s


def run(image, surface, height, depth, ior, dispersion, smooth, edges, ctx):
    if image.shape[:2] != (ctx.height, ctx.width):
        image = place(image, ctx.width, ctx.height, "fill")
    f = gaussian_filter(surface, smooth) if smooth > 0.3 else np.asarray(surface, np.float32)
    h = f * np.float32(height)                      # surface height in pixels
    gy, gx = np.gradient(h)
    norm = np.sqrt(gx * gx + gy * gy + 1)
    nx, ny, nz = -gx / norm, -gy / norm, 1 / norm   # unit normal, pointing up
    travel = np.float32(depth) + h
    xs, ys = warp.grid(*h.shape)

    def look(index):
        dx, dy = _offsets(nx, ny, nz, travel, index)
        return warp.sample(image, xs + dx, ys + dy, edges)

    if dispersion <= 0:
        return look(ior)
    samples = [look(max(1.0, ior + d)) for d in (-dispersion, 0.0, dispersion)]
    out = np.empty(image.shape, np.float32)
    if image.shape[2] == 3:
        for c in range(3):
            out[..., c] = samples[c][..., c]
        return out
    alpha = samples[1][..., 3]
    for c in range(3):
        a = samples[c][..., 3]
        straight = np.divide(samples[c][..., c], a, out=np.zeros_like(a), where=a > 1e-6)
        out[..., c] = straight * alpha
    out[..., 3] = alpha
    return out
