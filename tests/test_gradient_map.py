"""Gradient Map."""

import numpy as np
import pytest

from imgfx import algorithms, color
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def gmap():
    a = algorithms.load_file(algorithms.default_algorithms_dir() / "gradient_map.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


def run(alg, value, **values):
    return evaluate(alg, [value], values, 1.0)


RED, BLUE = [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]
ramp = np.linspace(0, 1, 101, dtype=np.float32)[None, :].repeat(3, 0)


def test_ends_and_stops(gmap):
    out = run(gmap, ramp, stops=2, color_1=RED, color_2=BLUE)
    assert out.shape == (3, 101, 3) and out.dtype == np.float32
    np.testing.assert_allclose(out[0, 0], [1, 0, 0], atol=1e-3)
    np.testing.assert_allclose(out[0, -1], [0, 0, 1], atol=1e-3)
    three = run(gmap, ramp, stops=3, color_1=RED, color_2=[0.0, 1.0, 0.0], color_3=BLUE, space="linear")
    np.testing.assert_allclose(three[0, 50], [0, 1, 0], atol=1e-3)  # the middle stop
    np.testing.assert_allclose(three[0, 25], [0.5, 0.5, 0], atol=2e-3)  # linear blend


def test_srgb_blend_is_halfway_in_srgb(gmap):
    out = run(gmap, ramp, stops=2, color_1=[0.0, 0.0, 0.0], color_2=[1.0, 1.0, 1.0], space="srgb")
    assert float(color.linear_to_srgb(out[0, 50:51, 0].copy())[0]) == pytest.approx(0.5, abs=2e-3)


def test_range_repeat_bands_reverse(gmap):
    base = dict(stops=2, color_1=[0.0, 0.0, 0.0], color_2=[1.0, 1.0, 1.0], space="linear")
    clamp = run(gmap, ramp, input_range=[0.25, 0.75], **base)[0, :, 0]
    assert clamp[:26].max() < 1e-3 and clamp[75:].min() > 0.999
    rep = run(gmap, ramp, input_range=[0.0, 0.5], repeat="repeat", **base)[0, :, 0]
    assert rep[49] > 0.95 and rep[51] < 0.05
    mir = run(gmap, ramp, input_range=[0.0, 0.5], repeat="mirror", **base)[0, :, 0]
    assert mir[50] > 0.99 and mir[100] < 1e-3
    bands = run(gmap, ramp, bands=4, **base)[0, :, 0]
    assert len(np.unique(np.round(bands, 4))) == 4
    rev = run(gmap, ramp, reverse=True, **base)[0, :, 0]
    assert rev[0] > 0.999 and rev[-1] < 1e-3


def test_image_maps_lightness_and_keeps_alpha(gmap):
    img = np.zeros((2, 2, 4), np.float32)
    img[0, 0] = [1, 1, 1, 1]
    img[0, 1] = [0.5, 0.5, 0.5, 0.5]  # premultiplied white at half alpha
    out = run(gmap, img, stops=2, color_1=RED, color_2=BLUE)
    assert out.shape == (2, 2, 4)
    np.testing.assert_allclose(out[0, 0], [0, 0, 1, 1], atol=1e-3)
    np.testing.assert_allclose(out[0, 1], [0, 0, 0.5, 0.5], atol=1e-3)
    np.testing.assert_allclose(out[1, 1], [0, 0, 0, 0], atol=1e-3)
    grey = np.full((1, 1, 3), float(color.srgb_to_linear(np.float32(0.5))), np.float32)
    mid = run(gmap, grey, stops=2, color_1=[0.0, 0.0, 0.0], color_2=[1.0, 1.0, 1.0], space="srgb")
    assert mid.shape == (1, 1, 3)
    assert float(color.linear_to_srgb(mid[0, 0, :1].copy())[0]) == pytest.approx(0.5, abs=0.06)
