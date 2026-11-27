"""Noise: fractal gradient (Perlin) noise, as a scalar around 0.5.

The noise is a function of position in full-resolution pixels: lattice corners are
hashed from their integer coordinates, the octave and the seed, so any resolution
samples the same pattern and a proxy matches a downsampled full render. Octaves finer
than about a pixel at the current scale are skipped (a downsample would average them
away), but still count towards the normalisation, so contrast doesn't change with scale.

Scale is the size of the coarsest lattice cell; each further octave halves it and
multiplies its weight by Roughness. Style "smooth" is the plain sum; "billow" folds
each octave (|n|, puffy blobs) and "ridged" turns it into sharp crests (1 - |n|).
Contrast stretches the result about 0.5 before clipping to 0..1.
"""

import numpy as np

from imgfx import noise

NAME = "Noise"
CATEGORY = "Generate"
DESCRIPTION = "Fractal noise that looks the same at every resolution."
INPUTS = {}
OUTPUT = "scalar"
PARAMS = {
    "scale":     {"type": "float", "default": 300.0, "min": 2.0, "max": 10000.0, "step": 1.0, "spatial": True,
                  "label": "Scale (px)"},
    "octaves":   {"type": "int", "default": 5, "min": 1, "max": 12},
    "roughness": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
    "style":     {"type": "enum", "default": "smooth", "options": ["smooth", "billow", "ridged"]},
    "contrast":  {"type": "float", "default": 1.0, "min": 0.1, "max": 5.0, "step": 0.05},
    "seed":      {"type": "seed", "default": 1},
}

# One octave has standard deviation noise.STD (folded: noise.FOLDED_STD). Octaves are
# independent, so a sum has standard deviation std * sqrt(sum of squared weights). The
# result maps one standard deviation to 0.2 at Contrast 1, so +-2.5 sigma spans 0..1.
_STD = {"smooth": noise.STD, "billow": noise.FOLDED_STD, "ridged": noise.FOLDED_STD}
_SIGMA = 0.2
_ROWS = 512  # rows per chunk, to bound temporary memory at full resolution


def run(scale, octaves, roughness, style, contrast, seed, ctx):
    w, h = ctx.width, ctx.height
    # Pixel centres in full-resolution pixels (scale is already multiplied by ctx.scale).
    xs = (np.arange(w, dtype=np.float64) + 0.5) / ctx.scale
    cell_full = scale / ctx.scale  # lattice cell in full-resolution pixels
    weights = [roughness ** o for o in range(octaves)]
    spread = _STD[style] * float(np.sqrt(sum(wt * wt for wt in weights)))
    out = np.zeros((h, w), np.float32)
    for r0 in range(0, h, _ROWS):
        ys = (np.arange(r0, min(h, r0 + _ROWS), dtype=np.float64)[:, None] + 0.5) / ctx.scale
        acc = np.zeros((len(ys), w), np.float32)
        for o, weight in enumerate(weights):
            cell = cell_full / 2**o
            if cell * ctx.scale < 1.0 or weight == 0:
                continue  # finer than a pixel here
            salt = noise.octave_salt(seed, o)
            n = noise.perlin(xs[None, :] / cell, ys / cell, salt)
            if style == "billow":
                n = 2 * np.abs(n) - np.float32(noise.FOLDED_MEAN)
            elif style == "ridged":
                n = np.float32(noise.FOLDED_MEAN) - 2 * np.abs(n)
            acc += np.float32(weight) * n
        out[r0:r0 + len(ys)] = acc
    return np.clip(0.5 + out * np.float32(contrast * _SIGMA / spread), 0, 1)
