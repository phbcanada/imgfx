"""Segment Mean: fill each segment with its average (a stained-glass or poster look).

Values may be an image or a scalar (e.g. Depth, flattened to one depth per segment).
Images are averaged as premultiplied colour and alpha, which weights colour by alpha,
so transparent pixels don't dim a segment's colour. Pixels with label 0 (no segment)
are left as they are. Mix blends between the input (0) and the averages (1).

Jitter changes each segment's lightness by a random amount up to ± Jitter (OKLab
lightness, drawn from Seed per segment id): the colour is scaled as a whole, which
moves lightness exactly and keeps hue and saturation. Scalars get the amount added.

Segments made at ANALYSIS_SIZE (Segments) are the same at proxy and full resolution,
so the averages, and the random values per id, are too.
"""

import numpy as np

from imgfx.align import place
from imgfx.color import rgb_to_oklab
from imgfx.filters import label_means

NAME = "Segment Mean"
CATEGORY = "Segments"
DESCRIPTION = "Fill each segment with its average colour or value."
INPUTS = {"values": ["image", "scalar"], "labels": "labels"}
OUTPUT = "same"
PARAMS = {
    "mix":    {"type": "float", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
    "jitter": {"type": "float", "default": 0.0, "min": 0.0, "max": 0.5, "step": 0.01},
    "seed":   {"type": "seed", "default": 1},
}


def run(values, labels, mix, jitter, seed, ctx):
    if values.shape[:2] != labels.shape:
        values = place(values, labels.shape[1], labels.shape[0], "fill")
    means = label_means(values, labels)
    if jitter > 0:
        change = (np.random.default_rng(seed).random(len(means)) * 2 - 1) * np.float32(jitter)
        if values.ndim == 2:
            means = means + change.astype(np.float32)
        else:
            straight = np.divide(means[:, :3], means[:, 3:4], out=np.zeros_like(means[:, :3]),
                                 where=means[:, 3:4] > 0) if means.shape[1] == 4 else means[:, :3]
            lightness = rgb_to_oklab(np.maximum(straight, 0))[:, 0]
            target = np.maximum(lightness + change, 0)
            # OKLab lightness is a cube root of linear values: scaling rgb by k moves it by k ** (1/3).
            k = np.divide(target, lightness, out=np.ones_like(lightness), where=lightness > 1e-6) ** 3
            means = means.copy()
            means[:, :3] *= k[:, None].astype(np.float32)
    filled = means[labels]
    out = values + np.float32(mix) * (filled - values)
    segment = labels != 0
    if values.ndim == 3:
        segment = segment[..., None]
    return np.where(segment, out, values).astype(np.float32)
