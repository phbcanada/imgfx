"""Per-segment operations: Segment Mean and Segment Mask."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.color import rgb_to_oklab
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("segment_mean", "segment_mask"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def run(alg, inputs, scale=1.0, **values):
    return evaluate(alg, inputs, values, scale)


def grid_labels(size, cell):
    """Square cells numbered from 1, row by row."""
    i = np.arange(size) // cell
    per_row = -(-size // cell)
    return (i[:, None] * per_row + i[None, :] + 1).astype(np.int32)


def test_segment_mean_fills_segments_with_alpha_weighted_means(algs):
    ids = np.array([[1, 1, 2, 0]], np.int32)
    img = np.array([[[0.5, 0, 0, 1.0], [0, 0, 0, 0], [0.2, 0.2, 0.2, 0.5], [0.3, 0.3, 0.3, 1]]], np.float32)
    out = run(algs["segment_mean"], [img, ids])
    np.testing.assert_allclose(out[0, 0], [0.25, 0, 0, 0.5])  # straight colour stays pure red at 0.5
    np.testing.assert_allclose(out[0, 0], out[0, 1])
    np.testing.assert_allclose(out[0, 2:], img[0, 2:])  # one pixel, and label 0: unchanged
    half = run(algs["segment_mean"], [img, ids], mix=0.5)
    np.testing.assert_allclose(half[0, 0], (img[0, 0] + out[0, 0]) / 2)


def test_segment_mean_of_a_scalar_and_a_canvas_of_another_size(algs):
    ids = np.zeros((4, 6), np.int32)
    ids[:, 3:] = 1
    depth = np.tile(np.arange(6, dtype=np.float32), (4, 1))
    out = run(algs["segment_mean"], [depth, ids])
    np.testing.assert_allclose(out[:, 3:], 4.0)
    np.testing.assert_allclose(out[:, :3], depth[:, :3])


def test_segment_mean_jitter_moves_lightness_and_keeps_hue(algs):
    ids = grid_labels(40, 10)
    img = np.broadcast_to(np.array([0.4, 0.1, 0.05], np.float32), (40, 40, 3)).copy()
    out = run(algs["segment_mean"], [img, ids], jitter=0.1, seed=7)
    lab_in, lab_out = rgb_to_oklab(img), rgb_to_oklab(out)
    dl = lab_out[..., 0] - lab_in[..., 0]
    assert np.abs(dl).max() <= 0.1 + 1e-4 and np.ptp(dl) > 0.05
    for y, x in [(5, 5), (25, 15), (35, 35)]:  # within a segment: one change; hue kept
        assert np.ptp(dl[y - 4:y + 4, x - 4:x + 4]) < 1e-5
        hue = np.arctan2(lab_out[y, x, 2], lab_out[y, x, 1])
        assert hue == pytest.approx(np.arctan2(lab_in[y, x, 2], lab_in[y, x, 1]), abs=1e-3)
    again = run(algs["segment_mean"], [img, ids], jitter=0.1, seed=7)
    np.testing.assert_array_equal(out, again)


def test_segment_mean_looks_the_same_at_proxy_and_full_resolution(algs):
    rng = np.random.default_rng(0)
    img = rng.random((400, 400, 4)).astype(np.float32)
    img[..., :3] *= img[..., 3:]
    ids = grid_labels(400, 40)
    values = {"jitter": 0.1}
    full = run(algs["segment_mean"], [img, ids], **values)
    proxy = run(algs["segment_mean"], [fields.resize(img, 100, 100), fields.resize(ids, 100, 100)], 0.25, **values)
    assert np.abs(fields.resize(full, 100, 100) - proxy).mean() < 0.01


def test_segment_mask_pick_takes_about_fraction_of_segments_per_seed(algs):
    ids = grid_labels(200, 10)  # 400 segments
    m = run(algs["segment_mask"], [ids], fraction=0.3, seed=3)
    per_segment = m[5::10, 5::10]
    assert set(np.unique(m)) <= {0.0, 1.0}
    assert 0.22 < per_segment.mean() < 0.38
    np.testing.assert_array_equal(m, run(algs["segment_mask"], [ids], fraction=0.3, seed=3))
    assert not np.array_equal(m, run(algs["segment_mask"], [ids], fraction=0.3, seed=4))
    np.testing.assert_array_equal(run(algs["segment_mask"], [ids], fraction=0.3, seed=3, invert=True), 1 - m)


def test_segment_mask_random_and_size(algs):
    ids = np.zeros((10, 30), np.int32)
    ids[:, 5:10], ids[:, 10:30] = 1, 2  # 0 (none) is 50 px, 1 is 50, 2 is 200
    rnd = run(algs["segment_mask"], [ids], mode="random")
    assert (rnd[:, :5] == 0).all() and np.ptp(rnd[:, 5:10]) == 0 and 0 < rnd[0, 5] < 1
    size = run(algs["segment_mask"], [ids], mode="size")
    np.testing.assert_allclose([size[0, 0], size[0, 7], size[0, 20]], [0, 0, 1])


def test_segment_mask_borders_are_width_pixels_wide(algs):
    ids = np.ones((20, 60), np.int32)
    ids[:, 30:] = 2
    thin = run(algs["segment_mask"], [ids], mode="borders", width=1.0)
    wide = run(algs["segment_mask"], [ids], mode="borders", width=6.0)
    assert thin[10].sum() == pytest.approx(1) and wide[10].sum() == pytest.approx(6)
    assert wide[:, :20].max() == 0


def test_segment_mask_looks_the_same_at_proxy_and_full_resolution(algs):
    ids = grid_labels(400, 40)
    for mode in ("pick", "borders", "size"):
        values = {"mode": mode, "width": 8.0, "feather": 4.0}
        full = run(algs["segment_mask"], [ids], **values)
        proxy = run(algs["segment_mask"], [fields.resize(ids, 100, 100)], 0.25, **values)
        assert np.abs(fields.resize(full, 100, 100) - proxy).mean() < 0.03, mode
