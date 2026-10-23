"""Constant generator and the Composite operator."""

import numpy as np
import pytest

from imgfx import algorithms, color
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("constant", "composite"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def test_constant_is_linear_and_premultiplied(algs):
    c = evaluate(algs["constant"], [], {"color": [1.0, 0.5, 0.0], "opacity": 0.5}, 1.0, canvas=(30, 20))
    assert c.shape == (20, 30, 4) and c.dtype == np.float32 and c.flags.writeable
    half = float(color.srgb_to_linear(np.float32(0.5)))
    assert np.allclose(c[7, 3], [0.5, 0.5 * half, 0.0, 0.5])


def composite(algs, fg, bg, **values):
    return evaluate(algs["composite"], [fg, bg], values, 1.0)


def rgba(r, g, b, a, shape=(4, 4)):
    """Premultiplied rgba from straight colour and alpha."""
    return np.broadcast_to(np.array([r * a, g * a, b * a, a], np.float32), (*shape, 4)).copy()


def test_over_opaque_rgb_foreground_hides_background(algs):
    bg = np.full((10, 12, 3), 0.2, np.float32)
    fg = np.full((10, 12, 3), 0.8, np.float32)
    out = composite(algs, fg, bg)
    assert out.shape == (10, 12, 4) and np.allclose(out[..., :3], 0.8) and np.allclose(out[..., 3], 1)


def test_porter_duff_modes(algs):
    fg = rgba(0, 0, 1, 0.5)   # blue at 50 % coverage
    bg = rgba(1, 0, 0, 0.6)   # red at 60 % coverage
    expected = {
        "over":    [0.6 * 0.5, 0, 0.5, 0.5 + 0.6 * 0.5],
        "inside":  [0, 0, 0.5 * 0.6, 0.5 * 0.6],
        "outside": [0, 0, 0.5 * 0.4, 0.5 * 0.4],
        "atop":    [0.6 * 0.5, 0, 0.5 * 0.6, 0.6],
    }
    for mode, want in expected.items():
        assert np.allclose(composite(algs, fg, bg, mode=mode)[0, 0], want), mode


def test_modes_with_an_opaque_rgb_background(algs):
    fg = rgba(0, 0, 1, 0.5)
    bg = np.ones((4, 4, 3), np.float32)
    assert np.allclose(composite(algs, fg, bg)[0, 0], [0.5, 0.5, 1.0, 1.0])
    assert np.allclose(composite(algs, fg, bg, mode="inside")[0, 0], fg[0, 0])
    assert np.allclose(composite(algs, fg, bg, mode="outside"), 0)
    assert np.allclose(composite(algs, fg, bg, mode="atop")[0, 0], [0.5, 0.5, 1.0, 1.0])


def test_fitted_images_leave_the_rest_transparent(algs):
    bg = np.full((10, 20, 3), 0.3, np.float32)
    fg = np.full((10, 10, 3), 0.9, np.float32)
    canvas = (20, 10)  # the graph passes the canvas: here the background's size
    out = evaluate(algs["composite"], [fg, bg], {"align": "fit"}, 1.0, canvas=canvas)
    assert np.allclose(out[5, 10], [0.9, 0.9, 0.9, 1]) and np.allclose(out[5, 0], [0.3, 0.3, 0.3, 1])
    # Inside: only where both are; the background beside the fitted foreground is dropped.
    inside = evaluate(algs["composite"], [fg, bg], {"align": "fit", "mode": "inside"}, 1.0, canvas=canvas)
    assert np.allclose(inside[5, 10], [0.9, 0.9, 0.9, 1]) and np.allclose(inside[5, 0], 0)


@pytest.mark.parametrize("mode, expected", [
    ("over", 0.2 + 0.6 - 0.2 * 0.6), ("inside", 0.2 * 0.6), ("outside", 0.2 * 0.4), ("atop", 0.6),
])
def test_two_mattes_give_a_matte(algs, mode, expected):
    a = np.full((4, 4), 0.2, np.float32)
    b = np.full((4, 4), 0.6, np.float32)
    out = composite(algs, a, b, mode=mode)
    assert out.shape == (4, 4) and out.dtype == np.float32 and np.allclose(out, expected)


def test_a_matte_with_an_image(algs):
    photo = np.full((4, 4, 3), 0.5, np.float32)
    matte = np.zeros((4, 4), np.float32)
    matte[:, 2:] = 1.5  # clipped to full coverage
    cut = composite(algs, photo, matte, mode="inside")  # the photo, cut out by the matte
    assert cut.shape == (4, 4, 4)
    assert np.allclose(cut[:, 2:], [0.5, 0.5, 0.5, 1]) and np.allclose(cut[:, :2], 0)
    shadow = composite(algs, np.clip(matte, 0, 1) * 0.5, photo)  # a half-strength matte over an image darkens it
    assert np.allclose(shadow[:, 2:], [0.25, 0.25, 0.25, 1]) and np.allclose(shadow[:, :2], [0.5, 0.5, 0.5, 1])
