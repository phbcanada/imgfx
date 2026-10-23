"""Displace: move an image's pixels along a vector field.

Each output pixel at p takes its colour from p - Amount * field(p) (bilinear), so
content moves in the direction of the field's offsets. Edges says what is fetched
from beyond the image: the nearest edge pixel, a mirror image, or the opposite side.
Premultiplied colour and alpha are sampled together, so transparency moves with the
colour. An image of a different size from the canvas is fitted to it (fill) first.
"""

import numpy as np

from imgfx import warp
from imgfx.align import place

NAME = "Displace"
CATEGORY = "Distort"
DESCRIPTION = "Move pixels along a vector field."
INPUTS = {"image": "image", "field": "vector"}
OUTPUT = "same"
PARAMS = {
    "amount": {"type": "float", "default": 1.0, "min": -5.0, "max": 5.0, "step": 0.01},
    "edges":  {"type": "enum", "default": "clamp", "options": list(warp.EDGES)},
}


def run(image, field, amount, edges, ctx):
    if image.shape[:2] != (ctx.height, ctx.width):
        image = place(image, ctx.width, ctx.height, "fill")
    xs, ys = warp.grid(*image.shape[:2])
    a = np.float32(amount)
    return warp.sample(image, xs - a * field[..., 0], ys - a * field[..., 1], edges)
