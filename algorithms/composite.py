"""Composite: combine a foreground with a background (Porter-Duff operators).

On premultiplied colour, with fg alpha aF and bg alpha aB, every channel (alpha too)
is out = fg * a + bg * b, where (a, b) is
- over:    (1, 1 - aF)   the foreground on top of the background;
- inside:  (aB, 0)       the foreground only where the background is ("in");
- outside: (1 - aB, 0)   the foreground only where the background isn't ("out");
- atop:    (aB, 1 - aF)  the foreground over the background, clipped to it.
An rgb image counts as opaque, so inside an opaque background is the whole
foreground and outside it nothing is left. The result is always rgba, since inside,
outside and atop give transparency. Both images are fitted to the canvas (Align);
the area a fitted or centred image doesn't cover is transparent. Mask Merge
composites through a mask instead.
"""

import numpy as np

from imgfx.align import MODES, place

NAME = "Composite"
CATEGORY = "Merge"
DESCRIPTION = "Combine a foreground with a background: over, inside, outside or atop."
INPUTS = {"foreground": "image", "background": "image"}
OUTPUT = "rgba"
PARAMS = {
    "mode":  {"type": "enum", "default": "over", "options": ["over", "inside", "outside", "atop"]},
    "align": {"type": "enum", "default": "fill", "options": list(MODES)},
}


def _rgba(image, ctx, align):
    """The image as rgba (opaque if rgb), fitted to the canvas."""
    if image.shape[2] == 3:
        image = np.concatenate([image, np.ones((*image.shape[:2], 1), np.float32)], axis=2)
    if image.shape[:2] != (ctx.height, ctx.width):
        image = place(image, ctx.width, ctx.height, align)
    return image


def run(foreground, background, mode, align, ctx):
    fg, bg = _rgba(foreground, ctx, align), _rgba(background, ctx, align)
    a_fg, a_bg = fg[..., 3:4], bg[..., 3:4]
    if mode == "over":
        a, b = np.float32(1), 1 - a_fg
    elif mode == "inside":
        a, b = a_bg, np.float32(0)
    elif mode == "outside":
        a, b = 1 - a_bg, np.float32(0)
    else:  # atop
        a, b = a_bg, 1 - a_fg
    return (fg * a + bg * b).astype(np.float32)
