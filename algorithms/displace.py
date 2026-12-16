"""Displace: move an image's pixels along a vector field.

Each output pixel at p takes its colour from p - Amount * field(p) (bilinear), so
content moves in the direction of the field's offsets. Edges says what is fetched
from beyond the image: the nearest edge pixel, a mirror image, or the opposite side.
Premultiplied colour and alpha are sampled together, so transparency moves with the
colour.

The image may also be a vector field or labels (segments); a mask arrives as a grey
image, as before, so a new Displace still takes the photo rather than a nearer
mask. Labels
take the nearest pixel, never a blend of ids. A vector field's offsets move as any
values do; Vectors says whether they also scale and turn with the warp (see
`imgfx.warp.carry_vectors`): displacing one field by another is how two warps are
combined. Vectors has no effect on other inputs.
"""

import numpy as np

from imgfx import warp

NAME = "Displace"
CATEGORY = "Distort"
DESCRIPTION = "Move pixels along a vector field."
INPUTS = {"image": ["image", "vector", "labels"], "field": "vector"}
OUTPUT = "same"
PARAMS = {
    "amount": {"type": "float", "default": 1.0, "min": -5.0, "max": 5.0, "step": 0.01},
    "edges":  {"type": "enum", "default": "clamp", "options": list(warp.EDGES)},
    "vectors": {"type": "enum", "default": "as they are", "options": list(warp.VECTORS)},
}


def run(image, field, amount, edges, vectors, ctx):
    xs, ys = warp.grid(*image.shape[:2])
    a = np.float32(amount)
    return warp.sample_any(image, xs - a * field[..., 0], ys - a * field[..., 1], edges, vectors)
