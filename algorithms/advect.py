"""Advect: carry an image along a vector field, following its flow in small steps.

Displace moves every pixel by one straight jump of its offset, so a swirling field
smears content across its curves instead of along them. Advect treats the field as
a current: content travels Amount × the field's length along it, in Steps small
steps that each re-read the direction where they land, so it follows bends. A
vortex then turns content as a true rotation, curl noise (Gradient Field "along" on
Noise) folds it like smoke or ink in water, and a burst zooms it. With 1 step it is
Displace, apart from the midpoint rule below.

Each output pixel traces its path backwards to find where its content came from,
using the midpoint rule (second-order Runge-Kutta) for each step, and is sampled
there once, so the image is never blurred by repeated resampling. Edges says what
is fetched from beyond the image, for the field and the image alike.

Resolution: vectors scale with the image and the number of steps is fixed, so each
path covers the same part of the image at every scale. Masks (scalars) can be
advected too, e.g. to stir a mask before using it.
"""

import cv2
import numpy as np

from imgfx import warp

NAME = "Advect"
CATEGORY = "Distort"
DESCRIPTION = "Carry the image along a vector field in small steps, following its curves (smoke, ink, vortices)."
INPUTS = {"image": ["image", "scalar"], "field": "vector"}
OUTPUT = "same"
PARAMS = {
    "amount": {"type": "float", "default": 1.0, "min": -20.0, "max": 20.0, "step": 0.01},
    "steps":  {"type": "int", "default": 16, "min": 1, "max": 200},
    "edges":  {"type": "enum", "default": "clamp", "options": list(warp.EDGES)},
}


def run(image, field, amount, steps, edges, ctx):
    x, y = warp.grid(*image.shape[:2])
    if amount == 0:
        return np.array(image, np.float32)
    k = np.float32(-amount / steps)  # backwards in time: where did this pixel's content come from?
    half = np.float32(k / 2)
    mx, my = np.empty_like(x), np.empty_like(y)
    for _ in range(steps):
        v = warp.sample(field, x, y, edges)
        cv2.scaleAdd(np.ascontiguousarray(v[..., 0]), float(half), x, dst=mx)
        cv2.scaleAdd(np.ascontiguousarray(v[..., 1]), float(half), y, dst=my)
        v = warp.sample(field, mx, my, edges)
        cv2.scaleAdd(np.ascontiguousarray(v[..., 0]), float(k), x, dst=x)
        cv2.scaleAdd(np.ascontiguousarray(v[..., 1]), float(k), y, dst=y)
    return warp.sample(image, x, y, edges)
