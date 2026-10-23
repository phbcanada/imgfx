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
