"""Mask Combine: combine two scalars (usually masks) into one.

min is an intersection ("and"), max a union ("or"), multiply a soft intersection,
screen a soft union (1 - (1-a)(1-b)), add and subtract are clipped at 0..1 when Clip
is on, difference is |a - b|. Invert B first turns min into "a and not b". The
result is clipped to 0..1 with Clip on, so masks stay masks; turn it off to keep
other ranges (e.g. combining depths or distances).
"""

import numpy as np

NAME = "Mask Combine"
CATEGORY = "Mask"
DESCRIPTION = "Combine two masks: intersect, union, multiply, add, subtract, difference."
INPUTS = {"a": "scalar", "b": "scalar"}
OUTPUT = "scalar"
PARAMS = {
    "operation": {"type": "enum", "default": "min",
                  "options": ["min", "max", "multiply", "screen", "add", "subtract", "difference"]},
    "invert_b":  {"type": "bool", "default": False, "label": "Invert B"},
    "clip":      {"type": "bool", "default": True},
}


def run(a, b, operation, invert_b, clip, ctx):
    if invert_b:
        b = 1 - b
    if operation == "min":
        out = np.minimum(a, b)
    elif operation == "max":
        out = np.maximum(a, b)
    elif operation == "multiply":
        out = a * b
    elif operation == "screen":
        out = 1 - (1 - a) * (1 - b)
    elif operation == "add":
        out = a + b
    elif operation == "subtract":
        out = a - b
    else:
        out = np.abs(a - b)
    if clip:
        out = np.clip(out, 0, 1)
    return np.asarray(out, np.float32)
