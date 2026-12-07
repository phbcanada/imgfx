"""Composite: combine a foreground with a background (Porter-Duff operators).

On premultiplied colour, with fg alpha aF and bg alpha aB, every channel (alpha too)
is out = fg * a + bg * b, where (a, b) is
- over:    (1, 1 - aF)   the foreground on top of the background;
- inside:  (aB, 0)       the foreground only where the background is ("in");
- outside: (1 - aB, 0)   the foreground only where the background isn't ("out");
- atop:    (aB, 1 - aF)  the foreground over the background, clipped to it.
Multiply is the W3C blend mode instead: out = fg * bg + fg * (1 - aB) + bg * (1 - aF)
for colour, alpha as over. Where both are opaque it is fg * bg; where either is
transparent the other shows unchanged.
Add is Porter-Duff "plus" (W3C plus-lighter): out = fg + bg on premultiplied colour,
alpha min(1, aF + aB), for glows and light. Colour isn't clipped: sums above 1 stay
(scene-referred), and a later Light stage can roll them off.
An rgb image counts as opaque, so inside an opaque background is the whole
foreground and outside it nothing is left.

Either input may also be a scalar matte, which counts as coverage only: alpha = the
matte (clipped to 0..1) with black colour. With two mattes the result is a matte,
the same formula on coverage: over is a soft union (a + b - ab), inside an
intersection (ab), outside a minus b (a(1 - b)), atop just b. Otherwise the result
is rgba, since inside, outside and atop give transparency; a matte foreground over
an image darkens it like a shadow.

Multiply and add are the exception: there a matte is an opaque grey of its value
(clipped to 0..1, not sRGB-decoded), so the image is scaled by the matte (a 0.5 matte
halves it) or brightened by it, rather than covered by black, which would be the same
as over. Two mattes multiply to their product, or add to their sum (not clipped).

Opacity fades the foreground as a layer's opacity does: its premultiplied colour and
alpha (a matte's coverage) are scaled by Opacity before compositing, so 0 leaves the
background unchanged in every mode except inside and outside (which keep only the
foreground, so 0 gives nothing), and for multiply and add the result fades evenly
between the background and the full blend.

Both inputs are fitted to the canvas (Align); the area a fitted or centred input
doesn't cover is transparent. Mask Merge composites through a mask instead.
"""

import numpy as np

from imgfx.align import MODES, place

NAME = "Composite"
CATEGORY = "Merge"
ALIGNS = True  # inputs arrive at their own size; Align fits them
DESCRIPTION = "Combine a foreground with a background (images or mattes): over, inside, outside, atop, multiply or add."
INPUTS = {"foreground": ["image", "scalar"], "background": ["image", "scalar"]}
OUTPUT = ["rgba", "scalar"]  # scalar when both inputs are mattes
PARAMS = {
    "mode":  {"type": "enum", "default": "over", "options": ["over", "inside", "outside", "atop", "multiply", "add"]},
    "opacity": {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
    "align": {"type": "enum", "default": "fill", "options": list(MODES)},
}


def _rgba(image, ctx, align, grey=False):
    """The input as rgba, fitted to the canvas: rgb is opaque, a matte is black coverage
    (or, with grey, an opaque grey of its value)."""
    if image.ndim == 2 and grey:
        image = np.repeat(np.clip(image, 0, 1)[..., None], 3, axis=2)
    if image.ndim == 2:
        cover = np.clip(image, 0, 1)[..., None]
        image = np.concatenate([np.zeros((*image.shape, 3), np.float32), cover], axis=2)
    elif image.shape[2] == 3:
        image = np.concatenate([image, np.ones((*image.shape[:2], 1), np.float32)], axis=2)
    if image.shape[:2] != (ctx.height, ctx.width):
        image = place(image, ctx.width, ctx.height, align)
    return image


def run(foreground, background, mode, opacity, align, ctx):
    mattes = foreground.ndim == 2 and background.ndim == 2
    grey = mode in ("multiply", "add") and not mattes
    fg, bg = _rgba(foreground, ctx, align, grey), _rgba(background, ctx, align, grey)
    if mattes:  # only coverage matters: compose the alpha channels alone
        fg, bg = fg[..., 3:4], bg[..., 3:4]
    if mattes and mode == "multiply":  # the matte is a grey: fade towards no change
        return (bg * (1 - np.float32(opacity) + np.float32(opacity) * fg))[..., 0].astype(np.float32)
    if opacity < 1:
        fg = fg * np.float32(opacity)
    a_fg, a_bg = fg[..., -1:], bg[..., -1:]
    if mode == "multiply":
        # Colour: fg bg + fg (1 - aB) + bg (1 - aF); alpha: the same with aF aB, i.e. as over.
        both = fg * bg
        both[..., 3:] = a_fg * a_bg
        return (both + fg * (1 - a_bg) + bg * (1 - a_fg)).astype(np.float32)
    if mode == "add":
        if mattes:
            return (fg + bg)[..., 0].astype(np.float32)
        out = (fg + bg).astype(np.float32)
        np.minimum(out[..., 3], 1, out=out[..., 3])
        return out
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
