"""Refine Mask: snap a rough mask to the image's edges (guided filter).

The guided filter of He, Sun and Tang (2010; the fast, subsampled variant of 2015),
reimplemented from the papers: within every window of about Radius, the refined
mask is a linear function of the image's colour, fitted to the rough mask. Where
the image is flat the mask is smoothed; where it has an edge, the mask's transition
moves onto that edge and takes its shape, down to hair-fine detail. Use it after
Range Mask, Mask Shape, Threshold, Subject Matte or a blurred mask, with Radius
about the size of the rough mask's error.

Edges sets which image contrasts count (the filter's epsilon is Edges²): colour
differences smaller than Edges (in OKLab) are smoothed over, larger ones guide the
mask. Guide "color" fits the mask to OKLab lightness and colour, so it can separate
areas of the same lightness; "lightness" uses lightness only.

The result is clipped to 0–1. For an rgba image, the colour of transparent pixels
counts as black.

Resolution: Radius is spatial. The filter's coefficients are computed on a grid
about Radius / 4 apart and applied to the canvas-sized image, so the cost doesn't
grow with Radius and a proxy and the full render fit the mask in the same way.
"""

import cv2
import numpy as np

from imgfx.color import rgb_to_oklab
from imgfx.filters import unpremultiply

NAME = "Refine Mask"
CATEGORY = "Mask"
DESCRIPTION = "Snap a rough mask to the image's edges (guided filter): soft, edge-hugging mattes."
INPUTS = {"mask": "scalar", "image": "image"}
OUTPUT = "scalar"
PARAMS = {
    "radius": {"type": "float", "default": 32.0, "min": 1.0, "max": 500.0, "step": 0.5, "spatial": True,
               "label": "Radius (px)"},
    "edges":  {"type": "float", "default": 0.05, "min": 0.001, "max": 0.5, "step": 0.001},
    "guide":  {"type": "enum", "default": "color", "options": ["color", "lightness"]},
}

_GRID = 4.0  # grid points per Radius


def _box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def _solve3(s, c):
    """Solve the symmetric 3×3 systems S·a = c per pixel. `s` holds (xx, xy, xz, yy,
    yz, zz), `c` three right-hand sides; Cramer's rule with cofactors."""
    xx, xy, xz, yy, yz, zz = s
    c0 = yy * zz - yz * yz
    c1 = xz * yz - xy * zz
    c2 = xy * yz - xz * yy
    c4 = xx * zz - xz * xz
    c5 = xy * xz - xx * yz
    c8 = xx * yy - xy * xy
    det = xx * c0 + xy * c1 + xz * c2
    a0 = (c0 * c[0] + c1 * c[1] + c2 * c[2]) / det
    a1 = (c1 * c[0] + c4 * c[1] + c5 * c[2]) / det
    a2 = (c2 * c[0] + c5 * c[1] + c8 * c[2]) / det
    return a0, a1, a2


def run(mask, image, radius, edges, guide, ctx):
    h, w = mask.shape
    rgb, _ = unpremultiply(image)
    lab = rgb_to_oklab(np.maximum(rgb, 0)).astype(np.float32)
    guide_full = [lab[..., 0]] if guide == "lightness" else [np.ascontiguousarray(lab[..., c]) for c in range(3)]
    step = max(1.0, radius / _GRID)
    gw, gh = max(1, round(w / step)), max(1, round(h / step))
    r = max(1, round(radius / step))

    def small(x):
        return cv2.resize(np.ascontiguousarray(x, np.float32), (gw, gh), interpolation=cv2.INTER_AREA)

    p = small(mask)
    g = [small(c) for c in guide_full]
    eps = np.float32(edges * edges)
    mean_p = _box(p, r)
    mean_g = [_box(c, r) for c in g]
    cov_gp = [_box(c * p, r) - m * mean_p for c, m in zip(g, mean_g)]
    if len(g) == 1:
        var = _box(g[0] * g[0], r) - mean_g[0] * mean_g[0]
        coeffs = [cov_gp[0] / (var + eps)]
    else:
        pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
        s = [_box(g[i] * g[j], r) - mean_g[i] * mean_g[j] + (eps if i == j else 0) for i, j in pairs]
        coeffs = list(_solve3(s, cov_gp))
    b = mean_p - sum(a * m for a, m in zip(coeffs, mean_g))
    out = cv2.resize(_box(b, r), (w, h), interpolation=cv2.INTER_LINEAR)
    for a, c in zip(coeffs, guide_full):
        out += cv2.resize(_box(a, r), (w, h), interpolation=cv2.INTER_LINEAR) * c
    return np.clip(out, 0, 1).astype(np.float32)
