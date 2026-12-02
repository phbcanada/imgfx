"""Pixel Sort and Flow Sort."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.color import rgb_to_oklab
from imgfx.filters import unpremultiply
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def flow():
    a = algorithms.load_file(algorithms.default_algorithms_dir() / "flow_sort.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


@pytest.fixture(scope="module")
def sort():
    a = algorithms.load_file(algorithms.default_algorithms_dir() / "pixel_sort.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


def run(alg, inputs, scale=1.0, **values):
    return evaluate(alg, inputs, values, scale)


def lightness(img):
    """OKLab lightness of straight colour, as Pixel Sort measures it."""
    rgb, _ = unpremultiply(img)
    return rgb_to_oklab(np.maximum(rgb, 0))[..., 0]


def noise(h, w, channels=3, seed=0):
    return np.random.default_rng(seed).random((h, w, channels)).astype(np.float32)


def same_pixels(a, b):
    """Whether a and b hold the same pixels (as whole rows of channels), in any order."""
    def rows(x):
        flat = x.reshape(-1, x.shape[-1])
        return flat[np.lexsort(flat.T[::-1])]
    return np.array_equal(rows(a), rows(b))


@pytest.mark.parametrize("angle, axis, sign", [(0.0, 1, 1), (90.0, 0, -1), (180.0, 1, -1), (-90.0, 0, 1)])
def test_pixel_sort_sorts_along_the_angle(sort, angle, axis, sign):
    img = noise(12, 16)
    out = run(sort, [img, np.ones((12, 16), np.float32)], angle=angle)
    assert (sign * np.diff(lightness(out), axis=axis) >= 0).all()
    assert same_pixels(out, img)
    down = run(sort, [img, np.ones((12, 16), np.float32)], angle=angle, order="descending")
    assert (sign * np.diff(lightness(down), axis=axis) <= 0).all()


def test_pixel_sort_sorts_each_run_and_leaves_the_rest(sort):
    img = noise(4, 20, channels=4)
    mask = np.zeros((4, 20), np.float32)
    mask[:, 2:8] = mask[:, 10:18] = 1
    out = run(sort, [img, mask])
    off = mask < 0.5
    np.testing.assert_array_equal(out[off], img[off])
    for a, b in [(2, 8), (10, 18)]:
        assert (np.diff(lightness(out[:, a:b]), axis=1) >= 0).all()
        for r in range(4):
            assert same_pixels(out[r, a:b], img[r, a:b])  # rgba pixels move whole, within their run


def test_pixel_sort_max_length_cuts_runs_and_min_length_skips_short_ones(sort):
    img = noise(30, 200)
    mask = np.ones((30, 200), np.float32)
    out = run(sort, [img, mask], max_length=20.0, seed=5)
    descents = (np.diff(lightness(out), axis=1) < 0).sum(axis=1)
    assert (descents >= 5).all() and (descents <= 11).all()  # 10 or 11 pieces per row
    assert not np.array_equal(out, run(sort, [img, mask], max_length=20.0, seed=6))
    short = np.zeros((30, 200), np.float32)
    short[:, 10:15] = short[:, 50:120] = 1
    kept = run(sort, [img, short], min_length=10.0)
    np.testing.assert_array_equal(kept[:, 10:15], img[:, 10:15])
    assert (np.diff(lightness(kept[:, 50:120]), axis=1) >= 0).all()


def test_pixel_sort_at_a_diagonal_moves_pixels_whole(sort):
    img = noise(60, 60, channels=4)
    mask = np.zeros((60, 60), np.float32)
    mask[10:50, 10:50] = 1
    out = run(sort, [img, mask], angle=45.0)
    assert same_pixels(out, img)
    np.testing.assert_array_equal(out[mask < 0.5], img[mask < 0.5])
    lit = lightness(out)
    up_right = lit[11:49, 12:50] - lit[12:50, 11:49]  # towards the top right
    assert up_right.mean() > 0.01


def test_pixel_sort_keys(sort):
    img = noise(5, 30)
    out = run(sort, [img, np.ones((5, 30), np.float32)], key="red")
    assert (np.diff(out[..., 0], axis=1) >= 0).all()
    lab = rgb_to_oklab(run(sort, [img, np.ones((5, 30), np.float32)], key="chroma"))
    assert (np.diff(np.hypot(lab[..., 1], lab[..., 2]), axis=1) >= -1e-6).all()


def test_pixel_sort_looks_the_same_at_proxy_and_full_resolution(sort):
    img = noise(400, 400, seed=3)
    y = np.arange(400)[:, None]
    mask = np.broadcast_to(((y // 40) % 2 == 0).astype(np.float32), (400, 400)).copy()
    values = {"max_length": 200.0}
    full = run(sort, [img, mask], **values)
    proxy = run(sort, [fields.resize(img, 100, 100), fields.resize(mask, 100, 100)], 0.25, **values)
    shrunk = fields.resize(full, 100, 100)
    # The random cuts differ, so compare the average ramp along the rows of sorted bands.
    rows = (np.arange(100) // 10) % 2 == 0
    ramp_full = lightness(shrunk)[rows].mean(axis=0)
    ramp_proxy = lightness(proxy)[rows].mean(axis=0)
    assert np.abs(ramp_full - ramp_proxy).mean() < 0.03


def uniform_field(h, w, dx, dy):
    f = np.empty((h, w, 2), np.float32)
    f[..., 0], f[..., 1] = dx, dy
    return f


def vortex(size):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) - (size - 1) / 2
    return np.dstack([-y, x])  # turning clockwise on screen (y points down)


@pytest.mark.parametrize("dx, angle", [(3.0, 0.0), (-3.0, 180.0)])
def test_flow_sort_on_a_straight_field_is_pixel_sort(flow, sort, dx, angle):
    img = noise(40, 50, 4, seed=1)
    img[..., :3] *= img[..., 3:]
    mask = (noise(40, 50, 1, seed=2)[..., 0] > 0.3).astype(np.float32)
    values = {"min_length": 3.0}  # not Max length: its random cuts are drawn per line, numbered differently
    straight = run(flow, [img, uniform_field(40, 50, dx, 0.0), mask], spacing=1.0, **values)
    assert np.array_equal(straight, run(sort, [img, mask], angle=angle, **values))


def test_flow_sort_follows_curves_and_moves_pixels_whole(flow):
    img = noise(120, 120, 4, seed=5)
    img[..., :3] *= img[..., 3:]
    mask = np.ones((120, 120), np.float32)
    mask[:30] = 0
    out = run(flow, [img, vortex(120), mask], spacing=3.0)
    assert same_pixels(out, img)
    assert np.array_equal(out[:30], img[:30])  # outside the mask: untouched
    # Sorting along circles: lightness changes smoothly around the centre, so it
    # varies much less between pixels next to each other on a circle than before.
    y, x = np.mgrid[0:120, 0:120] - 59.5
    ring = (np.hypot(x, y) > 35) & (np.hypot(x, y) < 50) & (np.arange(120)[:, None] >= 30)
    tangent_step = lambda a: np.abs(np.diff(lightness(a), axis=1))[ring[:, 1:] & (np.abs(y[:, 1:]) > 40)].mean()  # noqa: E731
    assert tangent_step(out) < 0.5 * tangent_step(img)


def test_flow_sort_looks_the_same_at_proxy_and_full_resolution(flow):
    img = noise(400, 400, seed=3)
    y = np.arange(400)[:, None]
    mask = np.broadcast_to(((y // 40) % 2 == 0).astype(np.float32), (400, 400)).copy()
    values = {"max_length": 200.0, "spacing": 4.0}
    full = run(flow, [img, uniform_field(400, 400, 2.0, 0.0), mask], **values)
    proxy = run(flow, [fields.resize(img, 100, 100), uniform_field(100, 100, 0.5, 0.0),
                       fields.resize(mask, 100, 100)], 0.25, **values)
    shrunk = fields.resize(full, 100, 100)
    rows = (np.arange(100) // 10) % 2 == 0
    ramp_full = lightness(shrunk)[rows].mean(axis=0)
    ramp_proxy = lightness(proxy)[rows].mean(axis=0)
    # As with Pixel Sort, the first proxy column averages the dark starts of runs away.
    assert np.abs(ramp_full - ramp_proxy).mean() < 0.04


def test_flow_sort_fade_blends_run_ends_into_the_original(flow):
    img = noise(20, 60, seed=7)
    mask = np.zeros((20, 60), np.float32)
    mask[:, 10:50] = 1  # one 40 px run per row
    field = uniform_field(20, 60, 2.0, 0.0)
    sharp = run(flow, [img, field, mask], spacing=1.0)
    soft = run(flow, [img, field, mask], spacing=1.0, fade=10.0)
    assert np.array_equal(soft[:, :10], img[:, :10]) and np.array_equal(soft[:, 50:], img[:, 50:])
    assert np.allclose(soft[:, 20:40], sharp[:, 20:40])  # more than Fade from either end
    # At the ends, mostly the original: 0.5 / 10 of the way to the sorted pixel.
    for col in (10, 49):
        assert np.allclose(soft[:, col], img[:, col] + 0.05 * (sharp[:, col] - img[:, col]), atol=1e-6)


def test_flow_sort_supersample_keeps_colour_and_leaves_the_rest(flow):
    img = noise(120, 120, 4, seed=5)
    img[..., :3] *= img[..., 3:]
    mask = np.ones((120, 120), np.float32)
    mask[:30] = 0
    for f in (2, 3):
        out = run(flow, [img, vortex(120), mask], spacing=3.0, supersample=f)
        assert out.shape == img.shape and out.dtype == np.float32
        assert np.allclose(out[:28], img[:28], atol=1e-6)  # outside the mask (and its blurred edge)
        assert np.isclose(out.sum(), img.sum(), rtol=1e-5)  # pixels only move, then are averaged
        # Still sorted along the circles, as without supersampling.
        y, x = np.mgrid[0:120, 0:120] - 59.5
        ring = (np.hypot(x, y) > 35) & (np.hypot(x, y) < 50) & (np.arange(120)[:, None] >= 30)
        step = lambda a: np.abs(np.diff(lightness(a), axis=1))[ring[:, 1:] & (np.abs(y[:, 1:]) > 40)].mean()  # noqa: E731
        assert step(out) < 0.5 * step(img)
