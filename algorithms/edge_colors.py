"""Edge Colors: the image's own colours along its edges, transparent elsewhere.

Alpha is the edge strength from Edges (see edges.py: gradient of OKLab lightness,
normalised so a full black-to-white step reaches 1 at Strength 1), times the input's
alpha. Colour is the input's unpremultiplied colour, premultiplied by that alpha, so
the result composites over anything as coloured lines. Threshold removes weaker edges,
as in Edges.

Blur is at least 2 px (at 4000 px): a default proxy of a large image can't show
finer detail, so a smaller blur would find different edges in the full render.
"""

import numpy as np

from imgfx.filters import edge_strength, threshold_edges, unpremultiply

NAME = "Edge Colors"
CATEGORY = "Extract"
DESCRIPTION = "The image's colours where it has edges, transparent where it is flat (rgba)."
INPUTS = {"image": "image"}
OUTPUT = "rgba"
PARAMS = {
    "blur":     {"type": "float", "default": 2.0, "min": 2.0, "max": 50, "step": 0.5, "spatial": True,
                 "label": "Blur (px)"},
    "strength": {"type": "float", "default": 2.0, "min": 0.1, "max": 20, "step": 0.1},
    "threshold": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01},
}


def run(image, blur, strength, threshold, ctx):
    rgb, alpha = unpremultiply(image)
    edges = threshold_edges(edge_strength(rgb, alpha, blur, strength), threshold)
    out = np.empty((*edges.shape, 4), np.float32)
    out[..., :3] = rgb * edges[..., None]
    out[..., 3] = edges
    return out
