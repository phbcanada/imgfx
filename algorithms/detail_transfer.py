"""Detail Transfer: the fine detail of one image on the light and colour of another.

Detail is measured on OKLab lightness: the lightness minus a smooth version of it.
Smoothing "edge-aware" keeps edges with a contrast above Edges in the smooth version
(the guided filter Light uses), so the detail is texture without the outlines of
large shapes; "blur" is a plain Gaussian, so the detail includes every edge finer
than Radius. Radius is the size the detail is measured below, as a percentage of
the canvas's long side.

Mode "replace" swaps the base image's own detail for the other image's: the result's
lightness is the base's smooth lightness plus Amount × the other's detail. "add"
keeps the base's detail and adds the other's on top.

Colour: the base's colour is scaled as a whole to reach the new lightness (OKLab
lightness of k·rgb is cbrt(k) times that of rgb), so its hue and saturation are kept
exactly and nothing is clipped. Near black that scale would be extreme, so dark
pixels get proportionally less detail. The base's alpha is kept; detail where the
other image is transparent counts as none.

Resolution: Radius is relative and the edge-aware filter works on a fixed grid, so
proxy and full render measure the same detail; the full render has finer detail
that the proxy can't show.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from imgfx.color import rgb_to_oklab
from imgfx.filters import edge_aware_base, unpremultiply

NAME = "Detail Transfer"
CATEGORY = "Merge"
DESCRIPTION = "Put the fine detail (texture) of a second image on the light and colour of the first."
INPUTS = {"base": "image", "detail": "image"}
OUTPUT = "same"
PARAMS = {
    "amount":    {"type": "float", "default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01},
    "radius":    {"type": "float", "default": 0.5, "min": 0.05, "max": 10.0, "step": 0.05,
                  "label": "Radius (% of long side)"},
    "mode":      {"type": "enum", "default": "replace", "options": ["replace", "add"]},
    "smoothing": {"type": "enum", "default": "edge-aware", "options": ["edge-aware", "blur"]},
    "edges":     {"type": "float", "default": 0.1, "min": 0.01, "max": 1.0, "step": 0.01},
}

_DARK = 0.02  # OKLab lightness below which detail fades out, to keep the colour scale bounded


def _lightness(image):
    rgb, alpha = unpremultiply(image)
    return rgb_to_oklab(np.maximum(rgb, 0))[..., 0], rgb, alpha


def _smooth(lightness, alpha, radius, smoothing, edges, long_side):
    if smoothing == "blur":
        sigma = radius / 100 * long_side
        if alpha is None:
            return gaussian_filter(lightness, sigma)
        w = gaussian_filter(alpha, sigma)
        return np.divide(gaussian_filter(lightness * alpha, sigma), w, out=np.array(lightness), where=w > 1e-6)
    return edge_aware_base(lightness, edges * edges, radius / 100, weight=alpha)


def run(base, detail, amount, radius, mode, smoothing, edges, ctx):
    long_side = max(ctx.width, ctx.height)
    l_detail, _, a_detail = _lightness(detail)
    d = l_detail - _smooth(l_detail, a_detail, radius, smoothing, edges, long_side)
    if a_detail is not None:
        d *= a_detail
    l_base, rgb, alpha = _lightness(base)
    start = _smooth(l_base, alpha, radius, smoothing, edges, long_side) if mode == "replace" else l_base
    target = np.maximum(start + np.float32(amount) * d, 0)
    k = ((target + _DARK) / (l_base + _DARK)) ** 3
    out = np.empty(base.shape, np.float32)
    out[..., :3] = rgb * k[..., None]
    if alpha is not None:
        out[..., :3] *= alpha[..., None]
        out[..., 3] = base[..., 3]
    return out
