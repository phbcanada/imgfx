"""Edges: how strongly perceptual lightness changes at each pixel.

The image's OKLab lightness is blurred by Blur, then the gradient magnitude is taken.
A sharp step in lightness of height h, blurred by a Gaussian of sigma s, has a peak
gradient of h / (sqrt(2 pi) s) per pixel; multiplying by sqrt(2 pi) s turns that back
into h, so the result means the same at every resolution (sigma is a spatial
parameter) and a full black-to-white edge reaches 1 at Strength 1.

Transparent pixels have no edges: the result is multiplied by alpha.
"""

import numpy as np
from scipy.ndimage import gaussian_filter, sobel

from imgfx.color import rgb_to_oklab

NAME = "Edges"
CATEGORY = "Extract"
DESCRIPTION = "Edge strength from changes in lightness: 0 where flat, 1 at a strong edge."
INPUTS = {"image": "image"}
OUTPUT = "scalar"
PARAMS = {
    "blur":     {"type": "float", "default": 2.0, "min": 0.5, "max": 50, "step": 0.5, "spatial": True,
                 "label": "Blur (px)"},
    "strength": {"type": "float", "default": 2.0, "min": 0.1, "max": 20, "step": 0.1},
}

MIN_SIGMA = 0.5  # pixels at the current scale; below this the blur would do nothing


def run(image, blur, strength, ctx):
    rgb = image[..., :3]
    alpha = image[..., 3] if image.shape[2] == 4 else None
    if alpha is not None:
        rgb = np.divide(rgb, alpha[..., None], out=np.zeros_like(rgb), where=alpha[..., None] > 0)
    lightness = rgb_to_oklab(np.maximum(rgb, 0))[..., 0]
    sigma = max(blur, MIN_SIGMA)
    smooth = gaussian_filter(lightness, sigma)
    # Sobel is 8 × the central difference across 3 rows: divide by 8 for a per-pixel slope.
    gx, gy = sobel(smooth, axis=1) / 8, sobel(smooth, axis=0) / 8
    out = np.hypot(gx, gy) * np.float32(np.sqrt(2 * np.pi) * sigma * strength)
    np.clip(out, 0, 1, out=out)
    if alpha is not None:
        out *= alpha
    return out.astype(np.float32)
