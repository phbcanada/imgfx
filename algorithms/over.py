"""Over: composite a foreground image over a background.

Porter-Duff "over" on premultiplied colour, with the foreground's coverage
multiplied by Opacity: out = bg * (1 - opacity * fg_alpha) + fg * opacity. An
opaque foreground at Opacity 1 hides the background. The result has the
background's layout: rgb stays rgb, rgba gets the combined alpha. Both images are
fitted to the canvas (Align); outside a fitted or centred foreground the background
shows through. Mask Merge does the same through a mask.
"""

import numpy as np

from imgfx.align import MODES, place

NAME = "Over"
CATEGORY = "Merge"
DESCRIPTION = "Composite a foreground image over a background."
INPUTS = {"background": "image", "foreground": "image"}
OUTPUT = "same"
PARAMS = {
    "opacity": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
    "align":   {"type": "enum", "default": "fill", "options": list(MODES)},
}


def run(background, foreground, opacity, align, ctx):
    if background.shape[:2] != (ctx.height, ctx.width):
        background = place(background, ctx.width, ctx.height, align)
    fg = foreground
    if fg.shape[:2] != (ctx.height, ctx.width):
        if fg.shape[2] == 3:
            # Opaque alpha, so the area outside a fitted or centred foreground is transparent, not black.
            fg = np.concatenate([fg, np.ones((*fg.shape[:2], 1), np.float32)], axis=2)
        fg = place(fg, ctx.width, ctx.height, align)
    k = np.float32(opacity)
    fg_alpha = fg[..., 3:4] * k if fg.shape[2] == 4 else k
    keep = 1 - fg_alpha
    out = np.empty(background.shape, np.float32)
    out[..., :3] = background[..., :3] * keep + fg[..., :3] * k
    if background.shape[2] == 4:
        out[..., 3:4] = background[..., 3:4] * keep + fg_alpha
    return out
