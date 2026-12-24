"""Subject Matte: a soft mask of the image's main subject (foreground), 0 to 1.

Model: BiRefNet-lite (MIT; Zheng et al. 2024), the ONNX export from onnx-community,
run with onnxruntime on the CPU (see imgfx.ml; needs the ml extra; weights are
downloaded on first use, about 220 MB). The image is converted to display sRGB and
squashed to the model's 1024 × 1024 input; its output (logits) goes through a sigmoid
and is resized back to the canvas. Invert swaps subject and background. Refine the
matte with Mask Shape.

It takes about 10 seconds, so it can wait for Run (LIVE = False). The model's output
is remembered for recent inputs (imgfx.ml.memo), so toggling Invert doesn't re-run
the model: Run is then immediate. It runs at ANALYSIS_SIZE, so proxy and full render
get the same matte. The result is multiplied by the input's alpha.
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
PARAMS = {
    "invert": {"type": "bool", "default": False},
}

MODEL = "birefnet-lite"
_SIZE = 1024


def run(image, invert, ctx):
    session = ml.model(MODEL)
    rgb, alpha = ml.to_display(image)
    h, w = rgb.shape[:2]
    x = ml.normalize(ml.resize(rgb, _SIZE, _SIZE))
    logits = ml.memo(MODEL, x, lambda: session.run(None, {session.get_inputs()[0].name: x})[0][0, 0])
    matte = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
    out = np.clip(ml.resize(matte, w, h), 0, 1)
    if invert:
        out = 1 - out
    if alpha is not None:
        out *= alpha
    return out.astype(np.float32)
