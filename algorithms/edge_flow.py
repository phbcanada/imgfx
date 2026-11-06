"""Edge Flow: offsets that run along the image's edges (or across them).

The direction comes from the structure tensor of OKLab lightness (imgfx.filters):
gradients after a Blur, averaged over Smooth. "along" points along edges and contour
lines, "across" points along the gradient. Directions are axes with no natural sign,
so each vector is given the sign that makes it point right (or down, if vertical); the
sign flips where the direction passes vertical, which matters for Displace (use small
amounts) but not for smearing along the flow.

Length is Amount (a percentage of the canvas's long side, so it means the same on
any image size) times coherence (1 for a clean straight edge, 0
where all directions are alike) times edge strength: the RMS slope normalised as in
Edges (a full black-to-white edge reaches 1 at Strength 1), capped at 1. Flat areas
get no offset. The result is multiplied by alpha.
"""

import numpy as np

from imgfx.color import rgb_to_oklab
from imgfx.filters import orientation, structure_tensor, unpremultiply

NAME = "Edge Flow"
CATEGORY = "Field"
DESCRIPTION = "Offsets along the image's edges, longest where edges are strong and straight."
INPUTS = {"image": "image"}
OUTPUT = "vector"
PARAMS = {
    "direction": {"type": "enum", "default": "along", "options": ["along", "across"]},
    "amount":    {"type": "float", "default": 0.5, "min": 0.0, "max": 25.0, "step": 0.05,
                  "label": "Amount (% of long side)"},
    "blur":      {"type": "float", "default": 2.0, "min": 0.5, "max": 50.0, "step": 0.5, "spatial": True,
                  "label": "Blur (px)"},
    "smooth":    {"type": "float", "default": 8.0, "min": 0.5, "max": 200.0, "step": 0.5, "spatial": True,
                  "label": "Smooth (px)"},
    "strength":  {"type": "float", "default": 4.0, "min": 0.1, "max": 50.0, "step": 0.1},
}


def run(image, direction, amount, blur, smooth, strength, ctx):
    rgb, alpha = unpremultiply(image)
    lightness = rgb_to_oklab(np.maximum(rgb, 0))[..., 0]
    jxx, jxy, jyy = structure_tensor(lightness, blur, smooth, alpha)
    angle, coherence, energy = orientation(jxx, jxy, jyy)
    # As in Edges: a blurred step of height h has peak slope h / (sqrt(2 pi) sigma).
    edge = np.clip(energy * np.float32(np.sqrt(2 * np.pi) * max(blur, 0.5) * strength), 0, 1)
    length = np.float32(amount / 100 * max(ctx.width, ctx.height)) * coherence * edge
    if alpha is not None:
        length *= alpha
    if direction == "along":
        angle = angle + np.float32(np.pi / 2)
    dx, dy = np.cos(angle), np.sin(angle)
    flip = (dx < -1e-6) | ((np.abs(dx) <= 1e-6) & (dy < 0))
    sign = np.where(flip, -1, 1).astype(np.float32)
    out = np.empty((*lightness.shape, 2), np.float32)
    out[..., 0] = dx * sign * length
    out[..., 1] = dy * sign * length
    return out
