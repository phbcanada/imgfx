"""imgfx.ml (conversions, registry, missing-extra errors) and the Depth and Subject Matte
algorithms. Model tests run only when the ml extra is installed and the weights are
already in the Hugging Face cache, so the suite never downloads anything."""

import re
import time

import numpy as np
import pytest

from imgfx import algorithms, fields, ml
from imgfx.color import srgb_to_linear
from imgfx.pipeline import AlgorithmError, evaluate


def load(name):
    a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


def weights_cached(name):
    try:
        ml.require(*ml.REGISTRY[name].packages)
        from huggingface_hub import try_to_load_from_cache
    except ml.MLUnavailable:
        return False
    info = ml.REGISTRY[name]
    return isinstance(try_to_load_from_cache(info.repo, info.weights, revision=info.revision), str)


def coffee():
    data = pytest.importorskip("skimage.data")
    return srgb_to_linear(data.coffee().astype(np.float32) / 255)  # 400 × 600 photo of a cup on a table


# --- no models needed ------------------------------------------------------------------

def test_to_display_unpremultiplies_and_encodes():
    rgba = np.zeros((2, 2, 4), np.float32)
    rgba[0, 0] = [0.1, 0.1, 0.1, 0.5]   # straight colour 0.2 (linear)
    rgba[0, 1] = [2.0, 0.0, 0.0, 1.0]   # out of range: clipped
    rgb, alpha = ml.to_display(rgba)
    assert abs(rgb[0, 0, 0] - 0.4845) < 1e-3  # sRGB encoding of 0.2
    assert abs(rgb[0, 1, 0] - 1.0) < 1e-6 and rgb[1, 1].max() == 0 and alpha[0, 0] == 0.5
    x = ml.normalize(rgb)
    assert x.shape == (1, 3, 2, 2) and x.dtype == np.float32
    assert abs(x[0, 0, 0, 1] - (1 - 0.485) / 0.229) < 1e-5


def test_registry_entries_are_pinned():
    for name, info in ml.REGISTRY.items():
        assert re.fullmatch(r"[0-9a-f]{40}", info.revision), name
        assert re.fullmatch(r"[0-9a-f]{64}", info.sha256), name
        assert info.licence and info.source and info.packages
        assert ml.describe(name)["weights_sha256"] == info.sha256
    for name in ("depth", "subject_matte"):
        assert load(name).run.__globals__["MODEL"] in ml.REGISTRY


def test_missing_extra_is_a_clear_stage_error(monkeypatch):
    with pytest.raises(ml.MLUnavailable, match="ml extra"):
        ml.require("imgfx_no_such_module")
    with pytest.raises(ml.ModelError, match="unknown model"):
        ml.model("nope")

    def missing(*modules):
        raise ml.MLUnavailable("needs the ml extra (torch is missing): pip install -e '.[ml]'")

    monkeypatch.setattr(ml, "require", missing)
    with pytest.raises(AlgorithmError, match="Depth: MLUnavailable: needs the ml extra"):
        evaluate(load("depth"), [np.zeros((20, 20, 3), np.float32)], {}, 1.0)


def test_memo_reuses_a_model_output_for_the_same_input():
    calls = []

    def compute():
        calls.append(1)
        return np.full((2, 2), float(len(calls)), np.float32)

    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    first = ml.memo("test-model", x, compute)
    assert np.array_equal(ml.memo("test-model", x.copy(), compute), first) and len(calls) == 1
    assert not first.flags.writeable
    ml.memo("test-model", x + 1, compute)
    assert len(calls) == 2
    for i in range(ml.MEMO_SIZE):  # older entries are forgotten
        ml.memo("test-model", x + 10 + i, compute)
    ml.memo("test-model", x, compute)
    assert len(calls) == 3 + ml.MEMO_SIZE


# --- with models -----------------------------------------------------------------------

@pytest.mark.skipif(not weights_cached("depth-anything-v2-small"), reason="ml extra or depth weights not available")
def test_depth_on_a_photo():
    img = coffee()
    out = evaluate(load("depth"), [img], {}, 1.0)
    assert out.shape == img.shape[:2] and out.min() >= 0 and out.max() <= 1
    assert out[300:, 150:450].mean() > out[:60].mean() + 0.2  # the saucer is nearer than the far table
    proxy = evaluate(load("depth"), [fields.resize(img, 300, 200)], {}, 0.5)
    assert np.abs(fields.resize(out, 300, 200) - proxy).mean() < 0.05  # same model input via ANALYSIS_SIZE


@pytest.mark.skipif(not weights_cached("birefnet-lite"), reason="ml extra or matte weights not available")
def test_subject_matte_on_a_photo():
    img = coffee()
    out = evaluate(load("subject_matte"), [img], {}, 1.0)
    assert out.shape == img.shape[:2] and out.min() >= 0 and out.max() <= 1
    assert out[150:250, 200:400].mean() > 0.8  # the cup
    assert out[:40, :80].mean() < 0.2           # the table in the corner
    t0 = time.perf_counter()
    inverted = evaluate(load("subject_matte"), [img], {"invert": True}, 1.0)
    assert time.perf_counter() - t0 < 2  # the model's output is remembered, not recomputed
    assert np.allclose(inverted, 1 - out, atol=1e-6)
