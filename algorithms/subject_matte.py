"""Subject Matte: a soft mask of the image's main subject (foreground), 0 to 1.

Model: BiRefNet-lite (MIT; Zheng et al. 2024), the ONNX export from onnx-community,
run with onnxruntime on the CPU (see imgfx.ml; needs the ml extra; weights are
downloaded on first use, about 220 MB). The image is converted to display sRGB and
squashed to the model's 1024 × 1024 input; its output (logits) goes through a sigmoid
and is resized back to the canvas. Refine the matte with Mask Shape.

It takes about 10 seconds, so it runs on request (LIVE = False). It runs at
ANALYSIS_SIZE, so proxy and full render get the same matte. The result is
multiplied by the input's alpha.
"""

import numpy as np

from imgfx import ml

NAME = "Subject Matte"
CATEGORY = "Extract"
DESCRIPTION = "Soft mask of the main subject (BiRefNet), 1 on the subject."
INPUTS = {"image": "image"}
OUTPUT = "scalar"
ANALYSIS_SIZE = 2048
LIVE = False
PARAMS = {}

MODEL = "birefnet-lite"
_SIZE = 1024


def run(image, ctx):
    session = ml.model(MODEL)
    rgb, alpha = ml.to_display(image)
    h, w = rgb.shape[:2]
    x = ml.normalize(ml.resize(rgb, _SIZE, _SIZE))
    logits = session.run(None, {session.get_inputs()[0].name: x})[0][0, 0]
    matte = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
    out = np.clip(ml.resize(matte, w, h), 0, 1)
    if alpha is not None:
        out *= alpha
    return out.astype(np.float32)
