"""Domain Warp: a field of offsets made of fractal noise warped by itself.

After Inigo Quilez's "domain warping" article (idea only): fractal noise is looked up
at positions that are themselves moved by fractal noise. Each of the field's two
components (dx, dy) is a fractal sum of gradient noise. With Iterations 0 that is the
field; each further iteration looks the noise up again at positions pushed along the
previous result by Warp × Scale, which folds the field into marbled, swirling bands.
Feed it to Displace for a single jump, or to Advect to carry the image along it.

Scale is the size of the coarsest noise cell, as a percentage of the canvas's long
side; each further octave halves it and multiplies its weight by Roughness. Amount
is the offset length, also a percentage of the long side: each component has a
standard deviation of 0.4 × Amount, so about 95 % of offsets are shorter than Amount.

Resolution: positions are measured in fractions of the long side, so the field is
the same continuous function at every scale. It is smooth at the finest octave's
cell size, so it is computed on a grid of at most a dozen points per finest cell
and resized up to the canvas, which keeps full renders fast. Octaves
finer than 2 pixels at the current scale are left out, but still count towards the
normalisation, so the strength doesn't change with scale. Iterations fold the field
into creases finer than the noise itself: with a high Warp and several Iterations at
a small Scale they get finer than a proxy pixel, and the proxy shows them softer
than the full render (at the defaults the two differ by about 2 %).
"""

import cv2
import numpy as np

from imgfx import noise

NAME = "Domain Warp"
CATEGORY = "Field"
DESCRIPTION = "Offsets made of noise warped by noise (marbling, liquid swirls), for Displace or Advect."
INPUTS = {}
OUTPUT = "vector"
PARAMS = {
    "amount":     {"type": "float", "default": 2.0, "min": 0.0, "max": 25.0, "step": 0.05,
                   "label": "Amount (% of long side)"},
    "scale":      {"type": "float", "default": 25.0, "min": 0.5, "max": 200.0, "step": 0.5,
                   "label": "Scale (% of long side)"},
    "octaves":    {"type": "int", "default": 4, "min": 1, "max": 10},
    "roughness":  {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
    "iterations": {"type": "int", "default": 2, "min": 0, "max": 4},
    "warp":       {"type": "float", "default": 1.5, "min": 0.0, "max": 6.0, "step": 0.05},
    "seed":       {"type": "seed", "default": 1},
}

_COMPONENT_STD = 0.4  # standard deviation of each component, in units of Amount
_POINTS_PER_CELL = 12  # grid points per finest noise cell before resizing up
_MIN_CELL = 2.0       # pixels at the current scale: finer octaves are left out
_ROWS = 512           # grid rows per chunk, to bound temporary memory


def _fbm(u, v, cell, weights, used, seed, channel):
    """Fractal sum at positions (u, v) (fractions of the long side), normalised to
    standard deviation 1."""
    acc = np.zeros(np.broadcast_shapes(u.shape, v.shape), np.float32)
    for o in used:
        c = cell / 2**o
        acc += np.float32(weights[o]) * noise.perlin(u / c, v / c, noise.octave_salt(seed, o, channel))
    norm = noise.STD * float(np.sqrt(sum(w * w for w in weights)))
    return acc / np.float32(norm)


def run(amount, scale, octaves, roughness, iterations, warp, seed, ctx):
    w, h = ctx.width, ctx.height
    long_px = max(w, h)  # the long side at the current scale
    if amount <= 0:
        return np.zeros((h, w, 2), np.float32)
    cell = scale / 100  # coarsest cell, in fractions of the long side
    weights = [roughness ** o for o in range(octaves)]
    used = [o for o in range(octaves) if weights[o] > 0 and cell / 2**o * long_px >= _MIN_CELL]
    if not used:
        return np.zeros((h, w, 2), np.float32)
    finest_px = cell / 2**used[-1] * long_px
    factor = min(1.0, _POINTS_PER_CELL / finest_px)
    gw, gh = max(2, int(np.ceil(w * factor))), max(2, int(np.ceil(h * factor)))
    # Grid point centres, in fractions of the long side (the grid spans the canvas).
    u = ((np.arange(gw, dtype=np.float64) + 0.5) * (w / gw) / long_px)[None, :]
    k = np.float32(_COMPONENT_STD * amount / 100 * long_px)
    push = warp * cell * _COMPONENT_STD  # how far one unit of the previous result moves the lookup
    field = np.empty((gh, gw, 2), np.float32)
    for r0 in range(0, gh, _ROWS):
        v = ((np.arange(r0, min(gh, r0 + _ROWS), dtype=np.float64) + 0.5) * (h / gh) / long_px)[:, None]
        uu, vv = np.broadcast_to(u, (len(v), gw)), np.broadcast_to(v, (len(v), gw))
        dx = _fbm(uu, vv, cell, weights, used, seed, 0)
        dy = _fbm(uu, vv, cell, weights, used, seed, 1)
        for i in range(iterations):
            pu, pv = uu + push * dx, vv + push * dy
            dx, dy = (_fbm(pu, pv, cell, weights, used, seed, 2 + 2 * i),
                      _fbm(pu, pv, cell, weights, used, seed, 3 + 2 * i))
        field[r0:r0 + len(v), :, 0] = dx * k
        field[r0:r0 + len(v), :, 1] = dy * k
    if (gw, gh) != (w, h):
        field = cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)
    return field
