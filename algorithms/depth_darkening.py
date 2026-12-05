"""Depth Darkening: darken what lies just behind an occluding edge, to separate depths.

After Luft, Colditz and Deussen, *Image Enhancement by Unsharp Masking the Depth
Buffer* (SIGGRAPH 2006). The depth (near = 1, as Depth gives) is blurred over Radius
and the depth subtracted: ΔD = blur(D) − D is positive where the neighbourhood is
nearer than the pixel, i.e. on the far side of an edge, which then gets a soft
shadow (a cheap ambient occlusion); negative ΔD marks the near side.

    k   = clip(Darken · max(ΔD, 0), 0, 1)       colour → colour·(1 − k) + Tint·alpha·k
    out = … · (1 + Brighten · max(−ΔD, 0))      a halo on the near side

ΔD is in depth units, so a jump of the full depth range gives up to about 0.5.
A Tint other than black colours the shadows (the paper's colour modulation). Feed
a white Constant as the image to see the darkening alone. Radius is spatial; the
blur is computed on a reduced copy when it is large, so it stays fast. Alpha is
unchanged.
"""

import numpy as np

from imgfx import heightfield

NAME = "Depth Darkening"
CATEGORY = "Finishing"
DESCRIPTION = "Shade the far side of depth edges (unsharp masking the depth): a cheap ambient occlusion."
INPUTS = {"image": "image", "depth": "scalar"}
OUTPUT = "same"
PARAMS = {
    "radius":   {"type": "float", "default": 80.0, "min": 1.0, "max": 1000.0, "step": 1.0, "spatial": True,
                 "label": "Radius (px)"},
    "darken":   {"type": "float", "default": 5.0, "min": 0.0, "max": 20.0, "step": 0.1},
    "brighten": {"type": "float", "default": 0.0, "min": 0.0, "max": 10.0, "step": 0.1},
    "tint":     {"type": "color", "default": [0.0, 0.0, 0.0]},
}


def run(image, depth, radius, darken, brighten, tint, ctx):
    dd = heightfield.unsharp(np.asarray(depth, np.float32), radius)
    k = np.clip(np.float32(darken) * np.maximum(dd, 0), 0, 1)[..., None]
    alpha = image[..., 3:4] if image.shape[2] == 4 else np.float32(1)
    out = np.empty(image.shape, np.float32)
    rgb = image[..., :3] * (1 - k) + np.asarray(tint, np.float32) * alpha * k
    if brighten > 0:
        rgb *= (1 + np.float32(brighten) * np.maximum(-dd, 0))[..., None]
    out[..., :3] = rgb
    if image.shape[2] == 4:
        out[..., 3] = image[..., 3]
    return out
