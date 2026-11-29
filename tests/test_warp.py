"""imgfx.warp: bilinear lookup at arbitrary positions."""

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from imgfx import warp


@pytest.mark.parametrize("edges, mode", [("clamp", "nearest"), ("mirror", "mirror"), ("wrap", "grid-wrap")])
def test_sample_matches_map_coordinates(edges, mode):
    rng = np.random.default_rng(0)
    img = rng.random((30, 40, 4)).astype(np.float32)
    xs, ys = warp.grid(30, 40)
    x = xs + rng.normal(0, 8, xs.shape).astype(np.float32)
    y = ys + rng.normal(0, 8, ys.shape).astype(np.float32)
    out = warp.sample(img, x, y, edges)
    ref = np.stack([map_coordinates(img[..., c], [y, x], order=1, mode=mode) for c in range(4)], axis=-1)
    np.testing.assert_allclose(out, ref, atol=1e-5)


def test_sample_keeps_the_layout_of_any_field():
    rng = np.random.default_rng(1)
    xs, ys = warp.grid(5, 7)
    for shape in [(5, 7), (5, 7, 1), (5, 7, 2), (5, 7, 3), (5, 7, 9)]:
        arr = rng.random(shape).astype(np.float32)
        out = warp.sample(arr, xs, ys)
        assert out.shape == shape and out.dtype == np.float32
        np.testing.assert_allclose(out, arr, atol=1e-6)


def test_sample_at_other_output_size_and_bad_edges():
    img = np.arange(12, dtype=np.float32).reshape(3, 4)
    x = np.full((2, 2), 1.5, np.float32)
    y = np.zeros((2, 2), np.float32)
    np.testing.assert_allclose(warp.sample(img, x, y), 1.5)
    with pytest.raises(ValueError):
        warp.sample(img, x, y, "repeat")


def test_sample_filtered_matches_sample_at_unit_footprint():
    rng = np.random.default_rng(2)
    img = rng.random((40, 50, 4)).astype(np.float32)
    x = rng.uniform(-5, 55, (20, 30)).astype(np.float32)
    y = rng.uniform(-5, 45, (20, 30)).astype(np.float32)
    for edges in warp.EDGES:
        np.testing.assert_allclose(warp.sample_filtered(img, x, y, 1.0, edges), warp.sample(img, x, y, edges), atol=1e-5)


def test_sample_filtered_averages_fine_detail():
    # A one-pixel checkerboard seen at a footprint of 8 averages to grey; plain sampling doesn't.
    yy, xx = np.mgrid[0:256, 0:256]
    img = ((xx + yy) % 2).astype(np.float32)
    x = np.linspace(20, 230, 500, dtype=np.float32)
    y = np.full_like(x, 128.0)
    filt = warp.sample_filtered(img, x, y, 8.0)
    assert np.abs(filt - 0.5).max() < 0.02
    assert np.abs(warp.sample(img, x, y) - 0.5).max() > 0.2
    # In between, levels blend: a footprint of 3 is between 2 and 4 and continuous.
    pyr = warp.Pyramid(img)
    a, b = pyr.sample(x, y, 2.999), pyr.sample(x, y, 3.001)
    np.testing.assert_allclose(a, b, atol=1e-3)


def test_sample_filtered_long_flat_lookups_and_channels():
    img = np.random.default_rng(3).random((30, 30, 3)).astype(np.float32)
    x = np.linspace(0, 29, 70000, dtype=np.float32)
    out = warp.sample_filtered(img, x, np.full_like(x, 10.0), np.full_like(x, 1.0))
    assert out.shape == (70000, 3)
    np.testing.assert_allclose(out[0], img[10, 0], atol=1e-6)
