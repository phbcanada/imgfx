"""Detail Transfer 2: the detail of one image, in a chosen size band, on the light and
colour of another.

Detail is measured on OKLab lightness as a band: the lightness blurred by the low end
of Detail size minus the lightness blurred by the high end (a difference of
Gaussians; a low end of 0 takes every pixel's detail). Sizes are a percentage of the
canvas's long side, so the proxy and the full render take the same band. The band is
the same everywhere in the image: unlike Detail Transfer's edge-aware mode, a busy
area doesn't lose its texture because its neighbourhood has contrast.

Keep outlines: large steps in lightness (the outlines of shapes) would come through
the band as halos. Keep outlines fades the detail out around steps of at least
Outline contrast (in lightness, 0–1), measured on the coarse version of the image
(blurred by the high end of the size), so fine texture, even strong texture, isn't
counted as an outline. It acts on both inputs: the other image's outlines aren't
transferred, and in replace mode the base keeps its own outlines sharp. At 0 every
area gets all of the band.

Mode "replace" removes the base's own detail in that band and puts the other image's
in its place, × Amount; "add" keeps the base's and adds the other's on top.

View: "result"; "detail", the detail that is added (× Amount) as grey, mid grey being
none; "where", how much of the other image's detail each area gets (white all, black
none), which shows what Keep outlines does.

Colour: as in Detail Transfer, the base's colour is scaled as a whole to reach the new
lightness, so hue and saturation are kept; dark pixels get proportionally less detail.
The base's alpha is kept; detail where the other image is transparent counts as none.
"""

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, sobel

from imgfx.color import rgb_to_oklab, srgb_to_linear
from imgfx.filters import edge_normaliser, unpremultiply, weighted_gaussian

NAME = "Detail Transfer 2"
CATEGORY = "Merge"
DESCRIPTION = "Put the detail of a second image, in a chosen size band, on the light and colour of the first."
INPUTS = {"base": "image", "detail": "image"}
OUTPUT = "same"
PARAMS = {
    "amount":           {"type": "float", "default": 1.0, "min": 0.0, "max": 4.0, "step": 0.01},
    "size":             {"type": "range", "default": [0.0, 0.5], "min": 0.0, "max": 10.0, "step": 0.05,
                         "label": "Detail size (% of long side)"},
    "mode":             {"type": "enum", "default": "replace", "options": ["replace", "add"]},
    "keep_outlines":    {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01},
    "outline_contrast": {"type": "float", "default": 0.2, "min": 0.02, "max": 1.0, "step": 0.01},
    "view":             {"type": "enum", "default": "result", "options": ["result", "detail", "where"]},
}

_DARK = 0.02      # OKLab lightness below which detail fades out, to keep the colour scale bounded
_MIN_SIGMA = 0.3  # pixels: a blur below this does nothing, so the band starts at the pixels themselves
_GRID_SIGMA = 3.0  # large blurs and the outline measure run on a grid where the blur is about this many cells


def _shrink(x, f):
    h, w = x.shape
    return cv2.resize(x, (max(1, round(w / f)), max(1, round(h / f))), interpolation=cv2.INTER_AREA)


def _grow(x, shape):
    return cv2.resize(x, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)


def _on_grid(x, weight, sigma):
    """x (and weight) shrunk so that `sigma` is about _GRID_SIGMA cells, and the factor."""
    f = max(1.0, sigma / _GRID_SIGMA)
    if f < 1.5:
        return x, weight, 1.0
    if weight is None:
        return _shrink(x, f), None, f
    ws = _shrink(weight, f)
    xs = np.divide(_shrink(x * weight, f), ws, out=np.zeros_like(ws), where=ws > 1e-6)
    return xs, ws, f


def _blur(x, weight, sigma):
    """Alpha-weighted Gaussian blur; large ones run on a smaller grid and are resized back."""
    if sigma < _MIN_SIGMA:
        return x
    xs, ws, f = _on_grid(x, weight, sigma)
    out = weighted_gaussian(xs, ws, sigma / f)
    return out if f == 1.0 else _grow(out, x.shape)


def _outline_weight(lightness, weight, sigma, keep, contrast):
    """1 where detail passes, falling to 1 − keep around steps of at least `contrast`,
    measured on the lightness blurred by `sigma` and spread over the halo's reach."""
    if keep <= 0 or sigma < _MIN_SIGMA:
        return None
    xs, ws, f = _on_grid(lightness, weight, sigma)
    s = sigma / f
    coarse = weighted_gaussian(xs, ws, s)
    step = np.hypot(sobel(coarse, axis=1), sobel(coarse, axis=0)) / 8 * np.float32(edge_normaliser(s))
    if ws is not None:
        step *= ws > 1e-6
    t = np.clip((step - 0.5 * contrast) / (0.5 * contrast), 0, 1)
    ramp = t * t * (3 - 2 * t)
    # Spread over the band's halo (about 1.5 sigma either side of the step): a blur with
    # gain is a smooth, round dilation, where a maximum filter left square blocks.
    ramp = np.clip(gaussian_filter(ramp, s) * 3, 0, 1)
    w = (1 - keep * ramp).astype(np.float32)
    return w if f == 1.0 else _grow(w, lightness.shape)


def _band(image, size, long_side, keep, contrast):
    """Lightness, its detail in the size band (× the outline weight), the weight, rgb and alpha."""
    rgb, alpha = unpremultiply(image)
    lightness = rgb_to_oklab(np.maximum(rgb, 0))[..., 0]
    lo, hi = (v / 100 * long_side for v in size)
    band = _blur(lightness, alpha, lo) - _blur(lightness, alpha, hi) if hi > lo else np.zeros_like(lightness)
    w = _outline_weight(lightness, alpha, hi, keep, contrast)
    if w is not None:
        band = band * w
    if alpha is not None:
        band = band * alpha
    return lightness, band.astype(np.float32), w, rgb, alpha


def _grey(value, like):
    out = np.ones(like.shape, np.float32)
    out[..., :3] = value[..., None]
    return out


def run(base, detail, amount, size, mode, keep_outlines, outline_contrast, view, ctx):
    long_side = max(ctx.width, ctx.height)
    _, d, w, _, a_detail = _band(detail, size, long_side, keep_outlines, outline_contrast)
    d = np.float32(amount) * d
    if view == "detail":
        return _grey(np.clip(0.5 + d, 0, None) ** 3, base)  # lightness to linear grey: mid grey is none
    if view == "where":
        where = np.ones(d.shape, np.float32) if w is None else w
        if a_detail is not None:
            where = where * a_detail
        return _grey(srgb_to_linear(np.clip(where, 0, 1).astype(np.float32)), base)
    l_base, own, _, rgb, alpha = _band(base, size, long_side, keep_outlines, outline_contrast)
    start = l_base - own if mode == "replace" else l_base
    target = np.maximum(start + d, 0)
    k = ((target + _DARK) / (l_base + _DARK)) ** 3
    out = np.empty(base.shape, np.float32)
    out[..., :3] = rgb * k[..., None]
    if alpha is not None:
        out[..., :3] *= alpha[..., None]
        out[..., 3] = base[..., 3]
    return out
