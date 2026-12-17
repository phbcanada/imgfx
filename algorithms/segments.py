"""Segments: split the image into regions of similar colour (superpixels).

"slic" (scikit-image SLIC) makes compact, roughly equal regions about Size pixels
across; Compactness trades colour accuracy (low) for regular shapes (high).
"felzenszwalb" (scikit-image) follows colour boundaries more freely and makes regions
of very different sizes; Size sets the typical size only roughly.

Colour distances are measured in OKLab (scaled x100, about CIELab's range) of the
unpremultiplied image. The algorithm runs at ANALYSIS_SIZE, so proxy and full render
get the same segments (their edges are blocky at full resolution). Ids start at 1;
pixels that are mostly transparent get 0 (no segment).
"""

import numpy as np
from skimage.segmentation import felzenszwalb, slic

from imgfx.color import rgb_to_oklab
from imgfx.filters import unpremultiply

NAME = "Segments"
CATEGORY = "Generate"
DESCRIPTION = "Regions of similar colour (superpixels), as labels."
INPUTS = {"image": "image"}
OUTPUT = "labels"
ANALYSIS_SIZE = 1536
PARAMS = {
    "method":      {"type": "enum", "default": "slic", "options": ["slic", "felzenszwalb"]},
    "size":        {"type": "float", "default": 80.0, "min": 4.0, "max": 2000.0, "step": 1.0, "spatial": True,
                    "label": "Size (px)"},
    "compactness": {"type": "float", "default": 10.0, "min": 0.1, "max": 100.0, "step": 0.1},
    "smooth":      {"type": "float", "default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1, "spatial": True,
                    "label": "Smooth (px)"},
}


def run(image, method, size, compactness, smooth, ctx):
    rgb, alpha = unpremultiply(image)
    lab = rgb_to_oklab(np.maximum(rgb, 0)) * np.float32(100)
    size = max(size, 2.0)
    mask = alpha > 0.5 if alpha is not None else None
    if mask is not None and not mask.any():
        return np.zeros(rgb.shape[:2], np.int32)
    if method == "slic":
        n = max(1, round(lab.shape[0] * lab.shape[1] / (size * size)))
        # slic rescales its input to 0..1 (over all channels) before measuring colour;
        # divide compactness by the same range so it keeps its CIELab-scale meaning.
        values = lab[mask] if mask is not None else lab
        span = max(float(values.max() - values.min()), 1e-6)
        labels = slic(lab, n_segments=n, compactness=compactness / span, sigma=smooth, convert2lab=False,
                      start_label=1, mask=mask, channel_axis=-1)
    else:
        # felzenszwalb's scale is a threshold on colour difference per region size; this
        # mapping gives regions of roughly Size across on typical photos.
        labels = felzenszwalb(lab, scale=size * size / 4, sigma=smooth, min_size=max(1, round(size * size / 8)),
                              channel_axis=-1) + 1
        if mask is not None:
            labels[~mask] = 0
    return labels.astype(np.int32)
