"""Smear: blur the image along the streamlines of a vector field (line integral convolution).

From each pixel a path follows the field, re-reading its direction at every step,
for Amount × the field's length there (in pixels; Edge Flow's lengths are already
pixels), and the image is averaged along it. "both sides" centres the path on the
pixel; "trail" runs it backwards only, so content leaves streaks in the direction
the field points, like motion blur. Falloff "linear" weights the path less towards
its ends. Smearing Noise along Edge Flow gives the classic LIC look.

Directions are followed as axes: a step's direction is flipped when it would turn
back on the previous one, so fields whose sign flips (Edge Flow's does where its
direction passes vertical) are followed smoothly.

Resolution: each side of the path is Samples steps of (path length / Samples), so
the path covers the same part of the image at every scale and the cost per pixel
doesn't depend on the scale (vectors scale with the image). Long smears may show
faint banding at full resolution that the proxy hides; raise Samples then.

Premultiplied colour and alpha are averaged together, which is the alpha-weighted
average of colour.
"""

import cv2
import numpy as np

from imgfx import warp
from imgfx.align import place

NAME = "Smear"
CATEGORY = "Distort"
DESCRIPTION = "Blur along the flow of a vector field (streaks, line integral convolution)."
INPUTS = {"image": "image", "field": "vector"}
OUTPUT = "same"
PARAMS = {
    "amount":  {"type": "float", "default": 1.0, "min": 0.0, "max": 20.0, "step": 0.05},
    "samples": {"type": "int", "default": 16, "min": 2, "max": 200},
    "shape":   {"type": "enum", "default": "both sides", "options": ["both sides", "trail"]},
    "falloff": {"type": "enum", "default": "box", "options": ["box", "linear"]},
    "edges":   {"type": "enum", "default": "clamp", "options": list(warp.EDGES)},
}

_STILL = 1e-3  # pixels; a field shorter than this has no direction


def _follow(image, field, x, y, dx, dy, step, weights, edges, acc):
    """Walk len(weights) steps from (x, y), starting along unit (dx, dy), adding
    weighted image samples to acc. OpenCV's arithmetic is used where it can write in
    place: it is multithreaded, several times faster than NumPy here."""
    x, y, dx, dy = x.copy(), y.copy(), dx.copy(), dy.copy()
    t = np.empty_like(x)
    for w in weights:
        cv2.add(x, cv2.multiply(step, dx, dst=t), dst=x)
        cv2.add(y, cv2.multiply(step, dy, dst=t), dst=y)
        cv2.scaleAdd(warp.sample(image, x, y, edges), w, acc, dst=acc)
        v = warp.sample(field, x, y, edges)
        vx, vy = np.ascontiguousarray(v[..., 0]), np.ascontiguousarray(v[..., 1])
        length = cv2.magnitude(vx, vy)
        still = length <= _STILL
        # 1 / length, signed so the new direction doesn't turn back on the old one.
        k = np.divide(1, length, out=np.zeros_like(length), where=~still)
        np.copysign(k, cv2.add(cv2.multiply(vx, dx), cv2.multiply(vy, dy)), out=k)
        np.copyto(vx, dx, where=still)  # where the field stops, keep going straight
        np.copyto(vy, dy, where=still)
        k[still] = 1
        cv2.multiply(vx, k, dst=dx)
        cv2.multiply(vy, k, dst=dy)


def run(image, field, amount, samples, shape, falloff, edges, ctx):
    if image.shape[:2] != (ctx.height, ctx.width):
        image = place(image, ctx.width, ctx.height, "fill")
    vx, vy = np.ascontiguousarray(field[..., 0]), np.ascontiguousarray(field[..., 1])
    length = cv2.magnitude(vx, vy)
    if amount <= 0 or not (length > _STILL).any():
        return np.array(image, np.float32)
    k = np.divide(1, length, out=np.zeros_like(length), where=length > _STILL)
    dx, dy = vx * k, vy * k
    sides = 2 if shape == "both sides" else 1
    step = (length * np.float32(amount / (sides * samples))).astype(np.float32)
    if falloff == "linear":
        weights = [1 - i / (samples + 1) for i in range(1, samples + 1)]
    else:
        weights = [1.0] * samples
    x, y = warp.grid(*length.shape)
    acc = np.array(image, np.float32)  # the pixel itself, weight 1
    _follow(image, field, x, y, -dx, -dy, step, weights, edges, acc)
    if sides == 2:
        _follow(image, field, x, y, dx, dy, step, weights, edges, acc)
    return acc / np.float32(1 + sides * sum(weights))
