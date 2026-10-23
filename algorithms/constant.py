"""Constant: the whole canvas filled with one colour.

The output is rgba (premultiplied), so Opacity below 1 gives a translucent layer
to composite with Over; at Opacity 1 it is opaque.
"""

import numpy as np

NAME = "Constant"
CATEGORY = "Generate"
DESCRIPTION = "Fill the canvas with one colour."
INPUTS = {}
OUTPUT = "rgba"
PARAMS = {
    "color":   {"type": "color", "default": [0.5, 0.5, 0.5]},
    "opacity": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
}


def run(color, opacity, ctx):
    pixel = np.array([*(c * opacity for c in color), opacity], np.float32)
    return np.broadcast_to(pixel, (ctx.height, ctx.width, 4)).copy()
