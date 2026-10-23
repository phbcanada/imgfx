"""Constant generator and the Over operator."""

import numpy as np
import pytest

from imgfx import algorithms, color
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("constant", "over"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def test_constant_is_linear_and_premultiplied(algs):
    c = evaluate(algs["constant"], [], {"color": [1.0, 0.5, 0.0], "opacity": 0.5}, 1.0, canvas=(30, 20))
    assert c.shape == (20, 30, 4) and c.dtype == np.float32 and c.flags.writeable
    half = float(color.srgb_to_linear(np.float32(0.5)))
    assert np.allclose(c[7, 3], [0.5, 0.5 * half, 0.0, 0.5])


def test_over_opaque_rgb_foreground_hides_background(algs):
    bg = np.full((10, 12, 3), 0.2, np.float32)
    fg = np.full((10, 12, 3), 0.8, np.float32)
    out = evaluate(algs["over"], [bg, fg], {}, 1.0)
    assert out.shape == bg.shape and np.allclose(out, 0.8)
    half = evaluate(algs["over"], [bg, fg], {"opacity": 0.5}, 1.0)
    assert np.allclose(half, 0.5)


def test_over_premultiplied_alpha(algs):
    bg = np.zeros((4, 4, 4), np.float32)
    bg[..., 0], bg[..., 3] = 0.6, 0.6           # red at 60 % coverage
    fg = np.zeros((4, 4, 4), np.float32)
    fg[..., 2], fg[..., 3] = 0.5, 0.5           # blue at 50 % coverage
    out = evaluate(algs["over"], [bg, fg], {}, 1.0)
    assert np.allclose(out[0, 0], [0.3, 0, 0.5, 0.8])
    # An rgb background stays rgb.
    out = evaluate(algs["over"], [np.ones((4, 4, 3), np.float32), fg], {}, 1.0)
    assert out.shape == (4, 4, 3) and np.allclose(out[0, 0], [0.5, 0.5, 1.0])


def test_over_fitted_rgb_foreground_leaves_background_visible(algs):
    bg = np.full((10, 20, 3), 0.3, np.float32)
    fg = np.full((10, 10, 3), 0.9, np.float32)
    out = evaluate(algs["over"], [bg, fg], {"align": "fit"}, 1.0)
    assert np.allclose(out[5, 10], 0.9) and np.allclose(out[5, 0], 0.3) and np.allclose(out[5, -1], 0.3)
