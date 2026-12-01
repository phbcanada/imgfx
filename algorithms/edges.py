"""Edges: how strongly perceptual lightness changes at each pixel.

The image's OKLab lightness is blurred by Blur, then the gradient magnitude is taken.
A sharp step in lightness of height h, blurred by a Gaussian of sigma s, has a peak
gradient of h / (sqrt(2 pi) s) per pixel; multiplying by sqrt(2 pi) s turns that back
into h, so the result means the same at every resolution (sigma is a spatial
parameter) and a full black-to-white edge reaches 1 at Strength 1. The sigma used
includes the discrete gradient's own smoothing (`imgfx.filters.edge_normaliser`),
which matters at small blurs, as in proxies of large images.
Blur is at least 2 px (at 4000 px): a default proxy of a large image can't show
finer detail, so a smaller blur would find different edges in the full render.

Threshold removes edges weaker than it (imgfx.filters.threshold_edges): accepted
edges keep their strength, and the cut-off fades over a narrow band so edges don't
end in jagged steps. Raise it to keep only the strongest edges.

Transparent pixels have no edges: the result is multiplied by alpha.
The computation is `imgfx.filters.edge_strength`, shared with Edge Colors.
"""

from imgfx.filters import edge_strength, threshold_edges, unpremultiply

NAME = "Edges"
CATEGORY = "Extract"
DESCRIPTION = "Edge strength from changes in lightness: 0 where flat, 1 at a strong edge."
INPUTS = {"image": "image"}
OUTPUT = "scalar"
PARAMS = {
    "blur":     {"type": "float", "default": 2.0, "min": 2.0, "max": 50, "step": 0.5, "spatial": True,
                 "label": "Blur (px)"},
    "strength": {"type": "float", "default": 2.0, "min": 0.1, "max": 20, "step": 0.1},
    "threshold": {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01},
}


def run(image, blur, strength, threshold, ctx):
    rgb, alpha = unpremultiply(image)
    return threshold_edges(edge_strength(rgb, alpha, blur, strength), threshold)
