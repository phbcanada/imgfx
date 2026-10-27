"""Composite: combine a foreground with a background (Porter-Duff operators).

On premultiplied colour, with fg alpha aF and bg alpha aB, every channel (alpha too)
is out = fg * a + bg * b, where (a, b) is
- over:    (1, 1 - aF)   the foreground on top of the background;
- inside:  (aB, 0)       the foreground only where the background is ("in");
- outside: (1 - aB, 0)   the foreground only where the background isn't ("out");
- atop:    (aB, 1 - aF)  the foreground over the background, clipped to it.
An rgb image counts as opaque, so inside an opaque background is the whole
foreground and outside it nothing is left.

Either input may also be a scalar matte, which counts as coverage only: alpha = the
matte (clipped to 0..1) with black colour. With two mattes the result is a matte,
the same formula on coverage: over is a soft union (a + b - ab), inside an
intersection (ab), outside a minus b (a(1 - b)), atop just b. Otherwise the result
is rgba, since inside, outside and atop give transparency; a matte foreground over
an image darkens it like a shadow.

Both inputs are fitted to the canvas (Align); the area a fitted or centred input
doesn't cover is transparent. Mask Merge composites through a mask instead.
"""

import numpy as np

from imgfx.align import MODES, place

NAME = "Composite"
CATEGORY = "Merge"
ALIGNS = True  # inputs arrive at their own size; Align fits them
DESCRIPTION = "Combine a foreground with a background (images or mattes): over, inside, outside or atop."
INPUTS = {"foreground": ["image", "scalar"], "background": ["image", "scalar"]}
OUTPUT = ["rgba", "scalar"]  # scalar when both inputs are mattes
PARAMS = {
    "mode":  {"type": "enum", "default": "over", "options": ["over", "inside", "outside", "atop"]},
    "align": {"type": "enum", "default": "fill", "options": list(MODES)},
}


def _rgba(image, ctx, align):
    """The input as rgba, fitted to the canvas: rgb is opaque, a matte is black coverage."""
    if image.ndim == 2:
        cover = np.clip(image, 0, 1)[..., None]
        image = np.concatenate([np.zeros((*image.shape, 3), np.float32), cover], axis=2)
    elif image.shape[2] == 3:
        image = np.concatenate([image, np.ones((*image.shape[:2], 1), np.float32)], axis=2)
    if image.shape[:2] != (ctx.height, ctx.width):
        image = place(image, ctx.width, ctx.height, align)
    return image


def run(foreground, background, mode, align, ctx):
    mattes = foreground.ndim == 2 and background.ndim == 2
    fg, bg = _rgba(foreground, ctx, align), _rgba(background, ctx, align)
    if mattes:  # only coverage matters: compose the alpha channels alone
        fg, bg = fg[..., 3:4], bg[..., 3:4]
    a_fg, a_bg = fg[..., -1:], bg[..., -1:]
    if mode == "over":
        a, b = np.float32(1), 1 - a_fg
    elif mode == "inside":
        a, b = a_bg, np.float32(0)
    elif mode == "outside":
        a, b = 1 - a_bg, np.float32(0)
    else:  # atop
        a, b = a_bg, 1 - a_fg
    out = (fg * a + bg * b).astype(np.float32)
    return out[..., 0] if mattes else out
