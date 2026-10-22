"""Gradient: a linear or radial ramp from 0 to 1, as a scalar.

Positions are measured in units of the canvas's long side, from the top-left corner,
so the ramp looks the same at every resolution and a radial gradient stays round on
a non-square canvas. Center X and Y are fractions of the canvas width and height.

Linear: 0.5 at the center, rising along Angle (0° = to the right, 90° = up) and
reaching 0 and 1 at Length / 2 either side of the center. Radial: 0 at the center,
1 at Radius. Beyond 0..1 the ramp is clamped, repeated (a sawtooth) or mirrored (a
triangle wave), then shaped by Falloff.
"""

import numpy as np

NAME = "Gradient"
CATEGORY = "Generate"
DESCRIPTION = "A linear or radial ramp from 0 to 1."
INPUTS = {}
OUTPUT = "scalar"
PARAMS = {
    "shape":    {"type": "enum", "default": "linear", "options": ["linear", "radial"]},
    "angle":    {"type": "float", "default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0, "label": "Angle (°)"},
    "center_x": {"type": "float", "default": 0.5, "min": -0.5, "max": 1.5, "step": 0.01},
    "center_y": {"type": "float", "default": 0.5, "min": -0.5, "max": 1.5, "step": 0.01},
    "size":     {"type": "float", "default": 1.0, "min": 0.01, "max": 4.0, "step": 0.01,
                 "label": "Length / radius"},
    "repeat":   {"type": "enum", "default": "clamp", "options": ["clamp", "repeat", "mirror"]},
    "falloff":  {"type": "enum", "default": "linear", "options": ["linear", "smooth", "ease in", "ease out"]},
    "invert":   {"type": "bool", "default": False},
}


def run(shape, angle, center_x, center_y, size, repeat, falloff, invert, ctx):
    w, h = ctx.width, ctx.height
    unit = max(w, h)  # pixels per unit of the long side, at this scale
    x = ((np.arange(w, dtype=np.float32) + 0.5) - center_x * w) / unit
    y = ((np.arange(h, dtype=np.float32) + 0.5) - center_y * h) / unit
    if shape == "radial":
        t = np.hypot(x[None, :], y[:, None]) / np.float32(size)
    else:
        a = np.radians(angle)
        # y points down on screen, so "up" is -y.
        t = 0.5 + (x[None, :] * np.float32(np.cos(a)) - y[:, None] * np.float32(np.sin(a))) / np.float32(size)

    if repeat == "repeat":
        t = t % 1.0
    elif repeat == "mirror":
        t = 1.0 - np.abs((t % 2.0) - 1.0)
    else:
        t = np.clip(t, 0.0, 1.0)

    if falloff == "smooth":
        t = t * t * (3 - 2 * t)
    elif falloff == "ease in":
        t = t * t
    elif falloff == "ease out":
        t = 1 - (1 - t) ** 2
    if invert:
        t = 1 - t
    return np.ascontiguousarray(t, dtype=np.float32)
