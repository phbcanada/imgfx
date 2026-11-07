"""Field Mask: scale, turn and mask a vector field.

Every offset is turned by Rotate (counter-clockwise on screen, as Radial Field's
Direction; 90° turns Edge Flow's "along" into "across" and a burst into a vortex),
multiplied by Amount (negative reverses it) and by the mask, so the field only acts
where the mask is on and fades with it. Invert uses 1 - mask instead.

Use it to limit any field to a region: Edge Flow only on the subject (Subject Matte),
a Radial Field only in the sky (Range Mask), noise flow only away from edges (Edges,
inverted). Feather or blur the mask first (Mask Shape) for a soft transition: a hard
mask edge tears the image where the offsets stop.

Resolution: vectors are already in pixels of their own array and the mask is 0–1, so
the result means the same at every scale. The mask isn't clipped: values above 1
lengthen the offsets.
"""

import numpy as np

NAME = "Field Mask"
CATEGORY = "Field"
DESCRIPTION = "Scale, turn and mask a vector field, so it only acts where the mask is on."
INPUTS = {"field": "vector", "mask": "scalar"}
OUTPUT = "vector"
PARAMS = {
    "amount": {"type": "float", "default": 1.0, "min": -4.0, "max": 4.0, "step": 0.01},
    "rotate": {"type": "float", "default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0, "label": "Rotate (°)"},
    "invert": {"type": "bool", "default": False},
}


def run(field, mask, amount, rotate, invert, ctx):
    m = (1 - mask if invert else mask).astype(np.float32) * np.float32(amount)
    a = np.radians(rotate)
    c, s = np.float32(np.cos(a)), np.float32(np.sin(a))
    fx, fy = field[..., 0], field[..., 1]
    out = np.empty(field.shape, np.float32)
    out[..., 0] = (fx * c + fy * s) * m
    out[..., 1] = (fy * c - fx * s) * m
    return out
