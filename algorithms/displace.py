"""Displace: move an image's pixels along a vector field.

Each output pixel at p takes its colour from p - Amount * field(p) (bilinear), so
content moves in the direction of the field's offsets. Edges says what is fetched
from beyond the image: the nearest edge pixel, a mirror image, or the opposite side.
Premultiplied colour and alpha are sampled together, so transparency moves with the
colour. An image of a different size from the canvas is fitted to it (fill) first.
"""

import numpy as np
from scipy.ndimage import map_coordinates

from imgfx.align import place

NAME = "Displace"
CATEGORY = "Distort"
DESCRIPTION = "Move pixels along a vector field."
INPUTS = {"image": "image", "field": "vector"}
OUTPUT = "same"
PARAMS = {
    "amount": {"type": "float", "default": 1.0, "min": -5.0, "max": 5.0, "step": 0.01},
    "edges":  {"type": "enum", "default": "clamp", "options": ["clamp", "mirror", "wrap"]},
}

_MODES = {"clamp": "nearest", "mirror": "mirror", "wrap": "grid-wrap"}


def run(image, field, amount, edges, ctx):
    if image.shape[:2] != (ctx.height, ctx.width):
        image = place(image, ctx.width, ctx.height, "fill")
    h, w = image.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    coords = np.stack([ys - np.float32(amount) * field[..., 1], xs - np.float32(amount) * field[..., 0]])
    out = np.empty(image.shape, np.float32)
    for c in range(image.shape[2]):
        out[..., c] = map_coordinates(image[..., c], coords, order=1, mode=_MODES[edges])
    return out
