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

# Measured on one octave: gradient noise has mean 0 and standard deviation 0.217;
# folded (2|n|) it has mean 0.355 and standard deviation 0.25. Octaves are independent,
# so a sum has standard deviation std * sqrt(sum of squared weights). The result maps
# one standard deviation to 0.2 at Contrast 1, so +-2.5 sigma spans 0..1.
_STD = {"smooth": 0.217, "billow": 0.25, "ridged": 0.25}
_FOLDED_MEAN = 0.355
_SIGMA = 0.2
_ROWS = 512  # rows per chunk, to bound temporary memory at full resolution


def _hash(ix, iy, salt):
    """uint32 hash of integer lattice coordinates (wrapping arithmetic)."""
    h = ix.astype(np.uint32) * np.uint32(0x8DA6B343) ^ iy.astype(np.uint32) * np.uint32(0xD8163841) ^ np.uint32(salt)
    h ^= h >> np.uint32(16)
    h *= np.uint32(0x7FEB352D)
    h ^= h >> np.uint32(15)
    h *= np.uint32(0x846CA68B)
    h ^= h >> np.uint32(16)
    return h


def _perlin(px, py, salt):
    """2-D gradient noise at lattice coordinates (px: row vector, py: column vector)."""
    x0, y0 = np.floor(px), np.floor(py)
    fx, fy = (px - x0).astype(np.float32), (py - y0).astype(np.float32)
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)

    def corner(dx, dy):
        ang = _hash(x0 + dx, y0 + dy, salt).astype(np.float32) * np.float32(2 * np.pi / 2**32)
        return np.cos(ang) * (fx - dx) + np.sin(ang) * (fy - dy)

    ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10)  # quintic fade
    uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    top = corner(0, 0) + ux * (corner(1, 0) - corner(0, 0))
    bottom = corner(0, 1) + ux * (corner(1, 1) - corner(0, 1))
    return top + uy * (bottom - top)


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
            salt = (seed * 0x9E3779B1 + o * 0x632BE5AB) & 0xFFFFFFFF
            n = _perlin(xs[None, :] / cell, ys / cell, salt)
            if style == "billow":
                n = 2 * np.abs(n) - np.float32(_FOLDED_MEAN)
            elif style == "ridged":
                n = np.float32(_FOLDED_MEAN) - 2 * np.abs(n)
            acc += np.float32(weight) * n
        out[r0:r0 + len(ys)] = acc
    return np.clip(0.5 + out * np.float32(contrast * _SIGMA / spread), 0, 1)
