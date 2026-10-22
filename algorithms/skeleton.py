"""Skeleton: the medial lines of a mask (its "centre lines").

The mask is blurred by Smooth (which removes the small branches noise would grow),
thresholded, and thinned to one-pixel lines (scikit-image `skeletonize`). The lines
are then drawn Width pixels wide with an anti-aliased edge, so they look the same at
proxy and full resolution. Smooth and Width are spatial. Branches shorter than about
Smooth may differ between proxy and full render.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.morphology import skeletonize

NAME = "Skeleton"
CATEGORY = "Mask"
DESCRIPTION = "Medial lines of a mask, drawn at a given width."
INPUTS = {"mask": "scalar"}
OUTPUT = "scalar"
PARAMS = {
    "threshold": {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
    "smooth":    {"type": "float", "default": 4.0, "min": 0.0, "max": 200.0, "step": 0.5, "spatial": True,
                  "label": "Smooth (px)"},
    "width":     {"type": "float", "default": 3.0, "min": 0.5, "max": 200.0, "step": 0.5, "spatial": True,
                  "label": "Width (px)"},
}


def run(mask, threshold, smooth, width, ctx):
    m = gaussian_filter(mask, smooth) if smooth > 0.3 else mask
    on = m >= threshold
    if not on.any():
        return np.zeros(mask.shape, np.float32)
    lines = skeletonize(on)
    if not lines.any():
        return np.zeros(mask.shape, np.float32)
    d = distance_transform_edt(~lines)
    # Width at least about a pixel, so thin lines don't vanish at proxy scale.
    return np.clip(max(width, 1.0) / 2 + 0.5 - d, 0, 1).astype(np.float32)
