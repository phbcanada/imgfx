"""Sketch Lines: one layer of pen or pencil strokes along a vector field, drawn over an image.

One layer of strokes as a stage of its own: chain several (paper → Sketch Lines →
Sketch Lines → ...), each with its own Threshold, Angle and stroke settings, to build
cross-hatching, and disable a stage to take its layer out. Each layer may follow its
own field (one along Tangent Flow of the photo, another along Depth's contours).

Tone is an image's perceptual lightness (OKLab lightness with Ottosson's toe,
`color.toe`, as in Gradient Map) or a scalar's value as it is (1 = white).
With Draw on: darks, strokes are drawn where the tone is darker than Threshold. Just
below it they come in thin and sparse, and they reach full Width and number 0.25 darker
(a fixed fade, so a smooth gradient gets no hard edge where the layer starts). With
lights, the same mirrored: strokes where the tone is lighter than Threshold, full 0.25
lighter, for highlights drawn in a light colour (chalk on toned paper); the same as
darks on the tone through Invert (lightness).

Strokes follow the field turned by Angle (counter-clockwise on screen; directions are
axes, so ±90° are the same). Angle jitter turns it further by smooth noise, about that
many degrees on average, varying over a few stroke lengths, so neighbouring strokes stay
parallel while regions lean a little; the streamlines stay evenly spaced. Strokes lie
on streamlines Spacing apart (`imgfx.streamlines`, Jobard and Lefer), cut into strokes
of about Length (± half) with gaps of a tenth of that; each stroke's width is Width
scaled by a random factor within 1 ± Width jitter; Taper thins its ends over that
fraction of its length. Softness shapes a stroke across its width, as in Line Drawing
and Thin Edges: at 0 solid with a one-pixel anti-aliased edge, towards 1 rolling off
smoothly from the centre line to the sides (a soft stroke looks about half as heavy,
like pencil or charcoal rather than pen). Each stroke is drawn on its own and strokes
combine as ink (two at 50 % make 75 %), so strokes wider than Spacing overlap and build
up: with Width above Spacing, Softness near 1 and a low Opacity, airbrush passes that
darken where they cross, rather than lines. The drawing is `imgfx.strokes.layer`.

Each stroke is drawn at Opacity, so where strokes overlap they build up (two at 0.3
give 0.51, as airbrush passes do; at Opacity 1 nothing changes). The ink, of Color, is
composited over the image (premultiplied over: an rgba image gets
more opaque where there is ink). An rgba tone's alpha limits the ink. Disabled, the
stage passes its image through, so a layer can be switched off.

Resolution: Spacing, Width and Length are spatial and the field scales with the image,
so a proxy shows the same density, angles and weight as the full render, but
streamlines are traced anew at each scale, so not the same strokes. Angle jitter's noise
is sampled on a fixed grid of the canvas, so it is the same at every scale. About
0.8 s on a 2000 px proxy at the default Spacing.
"""

import numpy as np

from imgfx import noise, strokes
from imgfx.color import rgb_to_oklab, toe
from imgfx.filters import unpremultiply

NAME = "Sketch Lines"
CATEGORY = "Extract"
DESCRIPTION = "One layer of pen or pencil strokes along a vector field, drawn over the image where the tone is darker than Threshold. Chain several for cross-hatching."
INPUTS = {"image": "image", "tone": ["image", "scalar"], "field": "vector"}
OUTPUT = "same"
PARAMS = {
    "draw":         {"type": "enum", "default": "darks", "options": ["darks", "lights"], "label": "Draw on"},
    "threshold":    {"type": "float", "default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01},
    "angle":        {"type": "angle", "default": 0.0, "min": -90.0, "max": 90.0, "step": 1.0},
    "angle_jitter": {"type": "float", "default": 6.0, "min": 0.0, "max": 45.0, "step": 0.5,
                     "label": "Angle jitter (°)"},
    "spacing":      {"type": "float", "default": 14.0, "min": 2.0, "max": 400.0, "step": 0.5, "spatial": True,
                     "label": "Spacing (px)"},
    "width":        {"type": "float", "default": 4.0, "min": 0.2, "max": 100.0, "step": 0.1, "spatial": True,
                     "label": "Width (px)"},
    "width_jitter": {"type": "float", "default": 0.3, "min": 0.0, "max": 1.0, "step": 0.01},
    "length":       {"type": "float", "default": 160.0, "min": 4.0, "max": 4000.0, "step": 1.0, "spatial": True,
                     "label": "Length (px)"},
    "taper":        {"type": "float", "default": 0.4, "min": 0.0, "max": 1.0, "step": 0.01},
    "softness":     {"type": "float", "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05},
    "color":        {"type": "color", "default": [0.0, 0.0, 0.0]},
    "opacity":      {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
    "seed":         {"type": "seed", "default": 1},
}

_FADE = 0.25        # tone below Threshold over which strokes come in
_WEIGHT = 0.7       # how much thinner strokes are where they come in
_DROPOUT = 0.5      # how many fewer
_LENGTH_JITTER = 0.5
_GAP = 0.1          # gap between strokes, as a fraction of Length
_MIN_SPACING = 1.5  # pixels at the current scale


def run(image, tone, field, draw, threshold, angle, angle_jitter, spacing, width, width_jitter, length, taper, softness,
        color, opacity, seed, ctx):
    h, w = field.shape[:2]
    if tone.ndim == 2:
        lightness, alpha = np.asarray(tone, np.float32), None
    else:
        rgb, alpha = unpremultiply(tone)
        lightness = toe(rgb_to_oklab(np.maximum(rgb, 0))[..., 0]).astype(np.float32)
    if draw == "lights":
        # Mirror the tone scale, so lights are measured as darks are.
        lightness, threshold = 1 - lightness, 1 - threshold

    ink = np.zeros((h, w), np.float32)
    if opacity > 0 and (lightness < threshold).any():
        f = strokes.turn(field, angle)
        if angle_jitter > 0:
            f = _jitter(f, angle_jitter, length, seed)
        length = max(length, 1.0)
        rng = np.random.default_rng(seed)
        ink = strokes.layer(lightness, f, threshold, _FADE, max(spacing, _MIN_SPACING), width, _WEIGHT, _DROPOUT,
                            length, _LENGTH_JITTER, _GAP * length, taper, rng, width_jitter, softness,
                            opacity)
        if alpha is not None:
            ink *= alpha

    out = np.array(image, np.float32)
    keep = (1 - ink)[..., None]
    out[..., :3] = out[..., :3] * keep + ink[..., None] * np.asarray(color, np.float32)
    if out.shape[-1] == 4:
        out[..., 3] = out[..., 3] * keep[..., 0] + ink
    return out


def _jitter(field, degrees, length, seed):
    """The field turned by smooth noise of about `degrees` on average, varying over a few
    stroke lengths (noise on a fixed grid of the canvas, so the same at every scale)."""
    h, w = field.shape[:2]
    cell = min(max(3 * length / max(h, w), 0.01), 1.0)
    turn = np.radians(degrees) * noise.fbm_canvas(w, h, cell, 2, 0.5, seed)
    c, s = np.cos(turn), np.sin(turn)
    out = np.empty_like(field)
    out[..., 0] = field[..., 0] * c + field[..., 1] * s
    out[..., 1] = field[..., 1] * c - field[..., 0] * s
    return out
