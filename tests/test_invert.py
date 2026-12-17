"""Invert."""

import numpy as np
import pytest

from imgfx import algorithms, color
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def inv():
    a = algorithms.load_file(algorithms.default_algorithms_dir() / "invert.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


def run(alg, image, **values):
    return evaluate(alg, [image], values, 1.0)


def srgb(x):
    return color.srgb_to_linear(np.asarray(x, np.float32))


def test_negative_inverts_each_channel_as_displayed(inv):
    img = srgb([[[1.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.2, 0.6, 0.9]]])
    out = color.linear_to_srgb(run(inv, img, mode="negative"))
    np.testing.assert_allclose(out[0], [[0, 1, 1], [0.5, 0.5, 0.5], [0.8, 0.4, 0.1]], atol=1e-3)
    twice = run(inv, run(inv, img, mode="negative"), mode="negative")
    np.testing.assert_allclose(twice, img, atol=1e-4)


def test_lightness_swaps_light_and_dark_and_keeps_hue(inv):
    grey = srgb(np.linspace(0, 1, 11, dtype=np.float32))[None, :, None].repeat(3, 2)
    out = run(inv, grey, mode="lightness")
    lr_in = color.toe(color.rgb_to_oklab(grey)[..., 0])
    lr_out = color.toe(color.rgb_to_oklab(np.maximum(out, 0))[..., 0])
    np.testing.assert_allclose(lr_out, 1 - lr_in, atol=2e-3)

    navy = srgb([[[0.1, 0.15, 0.45]]])
    light = run(inv, navy, mode="lightness")
    lab_in, lab_out = color.rgb_to_oklab(navy)[0, 0], color.rgb_to_oklab(light)[0, 0]
    assert lab_out[0] > 0.7
    hue = lambda lab: np.arctan2(lab[2], lab[1])
    assert abs(hue(lab_out) - hue(lab_in)) < 0.02
    # Saturated blue lands outside the gamut when light: compressed, still in range.
    blue = run(inv, np.array([[[0, 0, 1]]], np.float32), mode="lightness")
    assert blue.max() <= 1 and blue.min() > -0.02 and blue[0, 0, 2] > blue[0, 0, 0]


@pytest.mark.parametrize("mode", ["negative", "lightness"])
def test_alpha_is_kept(inv, mode):
    img = np.zeros((1, 3, 4), np.float32)
    img[0, 0] = [0.5, 0.5, 0.5, 0.5]  # premultiplied white at half alpha
    img[0, 1] = [0.0, 0.0, 0.0, 1.0]  # opaque black
    out = run(inv, img, mode=mode)
    np.testing.assert_allclose(out[..., 3], img[..., 3])
    np.testing.assert_allclose(out[0, 0, :3], 0, atol=1e-3)  # white became black, still half transparent
    np.testing.assert_allclose(out[0, 1, :3], 1, atol=1e-3)
    np.testing.assert_allclose(out[0, 2], 0)  # transparent stays transparent
