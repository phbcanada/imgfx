"""Line Drawing: coherent ink lines along the image's edges (flow-based difference of Gaussians).

After Kang, Lee and Chui, "Coherent Line Drawing" (2007), reimplemented from the
paper. The direction of the edges at every pixel comes from the structure tensor of
OKLab lightness (imgfx.filters, averaged over Smooth), standing in for the paper's
edge tangent flow. Then:

1. Across the edges: lightness is sampled along the gradient direction and filtered
   with a difference of Gaussians (sigma Width, and 1.6 × Width). Next to an edge,
   the darker side gets a negative response, which is where the line goes.
2. Along the edges: that response is averaged along the edge's streamline, with a
   Gaussian of sigma Length, following directions as axes. This joins broken
   pieces into long coherent strokes and removes isolated specks.

The response is normalised so that its strength is the lightness contrast of the
edge (a step in OKLab lightness of h gives about -h at the line), which makes
Threshold a contrast: edges weaker than it get no line. Ink is
tanh(Sharpness × (contrast beyond the threshold)), from 0 (paper) to 1 (ink): high
Sharpness gives solid lines, low gives lines that fade with the edge's contrast.

Softness shapes a line across its width, apart from how dark it is. At 0 the
cross-section is the tanh above, so high Sharpness makes lines both dark and
hard-sided. Towards 1 a line's darkness is set by the contrast at its centre (the
strongest response within reach across the line, 2 × Width either side), and the
ink falls away from there with the response itself (a smoothstep of its fraction of
that peak): a dark core that rolls off gradually all the way to the line's sides.

The output is rgba ink: Color, with coverage (alpha) 1 where there is ink and 0 on
the paper. Composite it over an image or paper; connected to a mask (scalar) input,
it counts as its alpha, so it works as a line mask too. Width, Smooth and Length are spatial, so
lines are as thick, relative to the image, at every scale; at proxy scale a Width
below half a pixel can't be shown and the proxy's lines look a little bolder. For
an rgba image the result is multiplied by alpha, and the outline of the opaque
area counts as an edge.
"""

import numpy as np
from scipy.special import ndtr

from imgfx import warp
from imgfx.color import rgb_to_oklab
from imgfx.filters import structure_tensor, unpremultiply

NAME = "Line Drawing"
CATEGORY = "Extract"
DESCRIPTION = "Coherent ink lines along the image's edges (flow-based difference of Gaussians), as coloured ink."
INPUTS = {"image": ["image", "scalar"]}
OUTPUT = "rgba"
PARAMS = {
    "width":     {"type": "float", "default": 2.0, "min": 0.5, "max": 20.0, "step": 0.1, "spatial": True,
                  "label": "Width (px)"},
    "length":    {"type": "float", "default": 8.0, "min": 0.0, "max": 50.0, "step": 0.5, "spatial": True,
                  "label": "Length (px)"},
    "smooth":    {"type": "float", "default": 10.0, "min": 0.5, "max": 100.0, "step": 0.5, "spatial": True,
                  "label": "Smooth (px)"},
    "threshold": {"type": "float", "default": 0.03, "min": 0.0, "max": 0.5, "step": 0.005},
    "sharpness": {"type": "float", "default": 25.0, "min": 1.0, "max": 200.0, "step": 1.0},
    "softness":  {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05},
    "color":     {"type": "color", "default": [0.0, 0.0, 0.0]},
}

_RATIO = 1.6        # surround sigma / centre sigma, as in the paper
_MIN_SIGMA = 0.5    # pixels at the current scale
_TAPS = 8           # samples on each side of a pixel, at most, for each filter
# The response of the continuous difference of Gaussians to a unit step, at its most
# negative: dividing by it turns the response into the step's height.
_t = np.linspace(-6, 0, 6001)
_PEAK = float(-(ndtr(_t) - ndtr(_t / _RATIO)).min())


def _gaussian_taps(sigma, reach):
    """Offsets k·step (k = -n..n) covering ±reach·sigma, at most _TAPS a side, spaced
    at most 1 px where that fits."""
    step = max(1.0, reach * sigma / _TAPS)
    n = max(1, int(np.ceil(reach * sigma / step)))
    return step, np.arange(-n, n + 1) * step


def _axis_direction(doubled, x, y, px, py):
    """Edge tangent (unit, along the edge) at (x, y), flipped to agree with (px, py).
    `doubled` holds (cos 2θ, sin 2θ) weighted by strength, θ the gradient angle."""
    d = warp.sample(doubled, x, y)
    theta = 0.5 * np.arctan2(d[..., 1], d[..., 0])
    tx, ty = -np.sin(theta), np.cos(theta)
    sign = np.where(tx * px + ty * py < 0, -1, 1).astype(np.float32)
    return tx * sign, ty * sign


def _soft_ink(contrast, xs, ys, gx, gy, sc, threshold, sharpness):
    """Ink with the darkness of the line's centre and a cross-section that follows the
    response: the peak contrast within 2 × sc either side across the line sets the
    darkness, and a smoothstep of contrast / peak the fade towards the sides."""
    _, offsets = _gaussian_taps(sc, 2.0)
    peak = np.array(contrast)
    for t in offsets:
        if t != 0:
            np.maximum(peak, warp.sample(contrast, xs + t * gx, ys + t * gy), out=peak)
    dark = np.tanh(np.float32(sharpness) * np.maximum(peak - np.float32(threshold), 0))
    r = np.clip(np.divide(contrast, peak, out=np.zeros_like(peak), where=peak > 1e-6), 0, 1)
    return (dark * r * r * (3 - 2 * r)).astype(np.float32)


def run(image, width, length, smooth, threshold, sharpness, softness, color, ctx):
    if image.ndim == 2:
        plane, alpha = np.asarray(image, np.float32), None
    else:
        rgb, alpha = unpremultiply(image)
        plane = rgb_to_oklab(np.maximum(rgb, 0))[..., 0]
    h, w = plane.shape
    sc = max(width, _MIN_SIGMA)
    jxx, jxy, jyy = structure_tensor(plane, sc, smooth, alpha)
    doubled = np.stack([jxx - jyy, 2 * jxy], axis=-1).astype(np.float32)
    theta = 0.5 * np.arctan2(doubled[..., 1], doubled[..., 0])
    gx, gy = np.cos(theta), np.sin(theta)
    xs, ys = warp.grid(h, w)

    # 1. Difference of Gaussians across the edge, along the gradient direction.
    ss = _RATIO * sc
    _, offsets = _gaussian_taps(ss, 3.0)
    kc = np.exp(-0.5 * (offsets / sc) ** 2)
    ks = np.exp(-0.5 * (offsets / ss) ** 2)
    kernel = (kc / kc.sum() - ks / ks.sum()).astype(np.float32)
    dog = np.zeros((h, w), np.float32)
    for t, k in zip(offsets, kernel):
        dog += k * (plane if t == 0 else warp.sample(plane, xs + t * gx, ys + t * gy))

    # 2. Gaussian average along the edge's streamline, both ways from each pixel.
    if length > 0:
        sm = max(length, _MIN_SIGMA)
        step, offsets = _gaussian_taps(sm, 2.0)
        n = (len(offsets) - 1) // 2
        weights = np.exp(-0.5 * (offsets[n + 1:] / sm) ** 2).astype(np.float32)
        acc = np.array(dog)
        total = 1.0 + 2 * float(weights.sum())
        t0x, t0y = -gy, gx
        for side in (1, -1):
            x, y = xs.copy(), ys.copy()
            px, py = side * t0x, side * t0y
            for wk in weights:
                x, y = x + step * px, y + step * py
                acc += wk * warp.sample(dog, x, y)
                px, py = _axis_direction(doubled, x, y, px, py)
        dog = acc / np.float32(total)

    contrast = -dog / np.float32(_PEAK)
    ink = np.tanh(np.float32(sharpness) * np.maximum(contrast - np.float32(threshold), 0)).astype(np.float32)
    if softness > 0:
        ink += np.float32(softness) * (_soft_ink(contrast, xs, ys, gx, gy, sc, threshold, sharpness) - ink)
    if alpha is not None:
        ink *= alpha
    out = np.empty((h, w, 4), np.float32)
    out[..., :3] = ink[..., None] * np.asarray(color, np.float32)  # premultiplied
    out[..., 3] = ink
    return out
