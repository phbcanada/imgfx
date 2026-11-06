"""Swirl Field: offsets that twirl and pinch the image around features.

Features are the regions of a mask (where it is at least Threshold, split into
connected parts) or the segments of a labels input (Segments, Voronoi). Each has a
centre c (its centroid) and a radius r = sqrt(area / pi). Around it, out to Reach × r,
content turns by up to Twirl degrees (counter-clockwise on screen for positive values)
and is pulled in (Pinch > 0) or pushed out (Pinch < 0), most at the centre and fading
to nothing at Reach by Falloff. Where features' reaches overlap, the one with the
strongest effect at that pixel wins.

The offsets are exact: Displace with Amount 1 shows at p the content from
c + (1 + Pinch × w) × rotate(p - c, Twirl × w), where w is the falloff weight, so even
large twirls are true rotations rather than one small step.

Resolution: centres and radii scale with the image and Reach is a multiple of the
feature's own radius, so proxy and full render twirl the same. Features smaller than
Min size across (a percentage of the canvas's long side) are left out; ones close to that size may come and go
between proxy and full render. Only the Max features largest are used.
"""

import numpy as np
from scipy.ndimage import label

from imgfx.filters import label_geometry

NAME = "Swirl Field"
CATEGORY = "Field"
DESCRIPTION = "Offsets that twirl and pinch around each feature of a mask or segmentation (use with Displace)."
INPUTS = {"features": ["scalar", "labels"]}
OUTPUT = "vector"
PARAMS = {
    "twirl":        {"type": "float", "default": 90.0, "min": -720.0, "max": 720.0, "step": 1.0, "label": "Twirl (°)"},
    "pinch":        {"type": "float", "default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01},
    "reach":        {"type": "float", "default": 2.0, "min": 0.1, "max": 20.0, "step": 0.05,
                     "label": "Reach (× radius)"},
    "falloff":      {"type": "enum", "default": "smooth", "options": ["smooth", "linear", "none"]},
    "threshold":    {"type": "float", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01},
    "min_size":     {"type": "float", "default": 0.25, "min": 0.0, "max": 100.0, "step": 0.05,
                     "label": "Min size (% of long side)"},
    "max_features": {"type": "int", "default": 32, "min": 1, "max": 1000},
}


def _weight(d, falloff):
    """Falloff weight for distance d in units of the reach: 1 at the centre, 0 from 1 on."""
    t = np.clip(1 - d, 0, 1)
    if falloff == "smooth":
        return t * t * (3 - 2 * t)
    if falloff == "linear":
        return t
    return (d < 1).astype(np.float32)


def run(features, twirl, pinch, reach, falloff, threshold, min_size, max_features, ctx):
    h, w = features.shape
    if np.issubdtype(features.dtype, np.integer):
        ids = features
    else:
        ids, _ = label(features >= threshold)
    out = np.zeros((h, w, 2), np.float32)
    if not ids.any():
        return out
    area, cx, cy = label_geometry(ids)
    radius = np.sqrt(area / np.pi)
    keep = np.flatnonzero((area > 0) & (2 * radius >= min_size / 100 * max(w, h)))
    keep = keep[keep != 0]
    keep = keep[np.argsort(-area[keep], kind="stable")][:max_features]

    best = np.zeros((h, w), np.float32)  # the strongest weight so far at each pixel
    turn = np.radians(twirl)
    for i in keep:
        r = reach * radius[i]
        x0, x1 = max(0, int(cx[i] - r)), min(w, int(np.ceil(cx[i] + r)) + 1)
        y0, y1 = max(0, int(cy[i] - r)), min(h, int(np.ceil(cy[i] + r)) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        ux = np.arange(x0, x1, dtype=np.float32)[None, :] - np.float32(cx[i])
        uy = np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(cy[i])
        wt = _weight(np.hypot(ux, uy) / np.float32(r), falloff).astype(np.float32)
        wins = wt > best[y0:y1, x0:x1]
        if not wins.any():
            continue
        angle = np.float32(turn) * wt
        cos, sin = np.cos(angle), np.sin(angle)
        s = np.maximum(1 + np.float32(pinch) * wt, 0)
        # Source of the content shown at p: c + s * rotate(p - c); on screen (y down)
        # this turns content counter-clockwise for positive angles.
        sx = s * (ux * cos - uy * sin)
        sy = s * (ux * sin + uy * cos)
        box = out[y0:y1, x0:x1]
        box[..., 0] = np.where(wins, ux - sx, box[..., 0])
        box[..., 1] = np.where(wins, uy - sy, box[..., 1])
        best[y0:y1, x0:x1] = np.where(wins, wt, best[y0:y1, x0:x1])
    return out
