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
the same continuous function at every scale. It is computed on a grid whose points
lie at fixed fractions of the long side, whatever the canvas size, and interpolated
to the pixels, so proxy and full render sample the same points and match (a grid
that depended on the pixel count changed with rounding, and with Iterations the
field changed with it). The grid has a dozen points per finest noise cell, and at
most 2048 points along the long side. Iterations fold the field into creases finer
than the noise itself; those finer than the grid are softened, alike at every size. On a smaller canvas the grid is averaged over about a
pixel before it is interpolated. Octaves finer than 2 points of that finest grid are
left out, but still count towards the normalisation.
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
_POINTS_PER_CELL = 12  # grid points per finest noise cell
_MAX_POINTS = 2048    # grid points along the long side at most
_MIN_CELL = 2.0       # grid points at the finest spacing: finer octaves are left out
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
    finest = 1 / _MAX_POINTS  # finest grid spacing, in fractions of the long side
    cell = scale / 100  # coarsest cell, in fractions of the long side
    weights = [roughness ** o for o in range(octaves)]
    used = [o for o in range(octaves) if weights[o] > 0 and cell / 2**o >= _MIN_CELL * finest]
    if not used:
        return np.zeros((h, w, 2), np.float32)
    step = max(cell / 2**used[-1] / _POINTS_PER_CELL, finest)  # grid spacing
    # Grid points at multiples of `step` from the top-left corner, one extra on every
    # side for the cubic interpolation.
    gw = int(np.ceil(w / long_px / step)) + 3
    gh = int(np.ceil(h / long_px / step)) + 3
    u = ((np.arange(gw, dtype=np.float64) - 1) * step)[None, :]
    k = np.float32(_COMPONENT_STD * amount / 100 * long_px)
    push = warp * cell * _COMPONENT_STD  # how far one unit of the previous result moves the lookup
    grid = np.empty((gh, gw, 2), np.float32)
    for r0 in range(0, gh, _ROWS):
        v = ((np.arange(r0, min(gh, r0 + _ROWS), dtype=np.float64) - 1) * step)[:, None]
        uu, vv = np.broadcast_to(u, (len(v), gw)), np.broadcast_to(v, (len(v), gw))
        dx = _fbm(uu, vv, cell, weights, used, seed, 0)
        dy = _fbm(uu, vv, cell, weights, used, seed, 1)
        for i in range(iterations):
            pu, pv = uu + push * dx, vv + push * dy
            dx, dy = (_fbm(pu, pv, cell, weights, used, seed, 2 + 2 * i),
                      _fbm(pu, pv, cell, weights, used, seed, 3 + 2 * i))
        grid[r0:r0 + len(v), :, 0] = dx * k
        grid[r0:r0 + len(v), :, 1] = dy * k
    # On a canvas coarser than the grid, average grid points over about a pixel, so a
    # small canvas shows the same field softened rather than point samples of it.
    px = 1 / (long_px * step)  # grid points per pixel
    if px > 1:
        grid = cv2.GaussianBlur(grid, (0, 0), 0.5 * px, borderType=cv2.BORDER_REPLICATE)
    # Pixel centres in grid coordinates.
    gx = ((np.arange(w, dtype=np.float64) + 0.5) / long_px / step + 1).astype(np.float32)
    field = np.empty((h, w, 2), np.float32)
    for r0 in range(0, h, _ROWS):
        r1 = min(h, r0 + _ROWS)
        gy = ((np.arange(r0, r1, dtype=np.float64) + 0.5) / long_px / step + 1).astype(np.float32)
        mx, my = np.broadcast_to(gx, (r1 - r0, w)), np.broadcast_to(gy[:, None], (r1 - r0, w))
        field[r0:r1] = cv2.remap(grid, np.ascontiguousarray(mx), np.ascontiguousarray(my),
                                 cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return field
