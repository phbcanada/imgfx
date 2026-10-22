"""Depth: how near each pixel is, 0 (far) to 1 (near), from a monocular depth model.

Model: Depth Anything V2 Small (Apache-2.0; Yang et al. 2024), through `transformers`,
on MPS when available (see imgfx.ml; needs the ml extra; weights are downloaded on
first use, about 100 MB). The model predicts relative inverse depth, so values are
only comparable within one image: they are normalised per image so the 1st percentile
maps to 0 and the 99th to 1 (transparent pixels are left out), then clipped.

The image is converted to display sRGB and resized so its short side is Model input
pixels (a multiple of 14, as the model needs): larger values give finer detail and
take longer. The model runs at ANALYSIS_SIZE, so proxy and full render see the same
input and get the same depth map; it is resized to the canvas afterwards.
"""

import numpy as np

from imgfx import ml

NAME = "Depth"
CATEGORY = "Extract"
DESCRIPTION = "Monocular depth (Depth Anything V2): 0 far, 1 near."
INPUTS = {"image": "image"}
OUTPUT = "scalar"
ANALYSIS_SIZE = 1536
PARAMS = {
    "model_input": {"type": "int", "default": 518, "min": 266, "max": 1022, "step": 28,
                    "label": "Model input (px)"},
}

MODEL = "depth-anything-v2-small"


def run(image, model_input, ctx):
    net, torch = ml.model(MODEL)
    rgb, alpha = ml.to_display(image)
    h, w = rgb.shape[:2]
    s = model_input / min(h, w)
    mh, mw = max(14, round(h * s / 14) * 14), max(14, round(w * s / 14) * 14)
    x = torch.from_numpy(ml.normalize(ml.resize(rgb, mw, mh))).to(ml.device())
    with torch.no_grad():
        d = net(pixel_values=x).predicted_depth[0].float().cpu().numpy()
    d = ml.resize(d, w, h)
    valid = d[alpha > 0.5] if alpha is not None and (alpha > 0.5).any() else d
    lo, hi = np.percentile(valid, [1, 99])
    out = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    if alpha is not None:
        out *= alpha
    return out.astype(np.float32)
