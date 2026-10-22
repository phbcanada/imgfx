"""Texture: how busy the image is at each place, 0 (flat) to 1 (strong texture).

Detail is the band of OKLab lightness between Gaussian blurs of Detail / 2 and
2 x Detail pixels (a difference of Gaussians), so smooth gradients and large shapes
don't count as texture. Its RMS over a Gaussian window of Window pixels is the local
texture energy, scaled by Gain and rolled off softly towards 1 (1 - exp(-x)).

Both sizes are spatial, so proxy and full render measure the same band of detail as
long as Detail is at least about a proxy pixel: detail finer than that can't be seen at
proxy scale (at the default 2000 px proxy of a 10k image, keep Detail >= 5 px).
Averages are weighted by alpha, so transparent areas don't create texture at their
borders; the result is multiplied by alpha.
"""

import numpy as np

from imgfx.color import rgb_to_oklab
from imgfx.filters import unpremultiply, weighted_gaussian

NAME = "Texture"
CATEGORY = "Extract"
DESCRIPTION = "Local texture energy: 0 where smooth, towards 1 where busy."
INPUTS = {"image": "image"}
OUTPUT = "scalar"
PARAMS = {
    "detail": {"type": "float", "default": 4.0, "min": 0.5, "max": 100.0, "step": 0.5, "spatial": True,
               "label": "Detail (px)"},
    "window": {"type": "float", "default": 20.0, "min": 1.0, "max": 500.0, "step": 1.0, "spatial": True,
               "label": "Window (px)"},
    "gain":   {"type": "float", "default": 40.0, "min": 0.5, "max": 200.0, "step": 0.5},
}


def run(image, detail, window, gain, ctx):
    rgb, alpha = unpremultiply(image)
    lightness = rgb_to_oklab(np.maximum(rgb, 0))[..., 0]
    s = max(detail, 0.5)
    fine = weighted_gaussian(lightness, alpha, s * 0.5) if s * 0.5 >= 0.5 else lightness
    band = fine - weighted_gaussian(lightness, alpha, s * 2)
    energy = np.sqrt(np.maximum(weighted_gaussian(band * band, alpha, max(window, 0.5)), 0))
    out = 1 - np.exp(-energy * np.float32(gain))
    if alpha is not None:
        out *= alpha
    return np.asarray(out, np.float32)
