"""Milestone 5 mask tools: Mask Shape, Contours, Mask Combine."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("mask_shape", "contours", "mask_combine"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def run(alg, inputs, at=1.0, **values):
    return evaluate(alg, inputs, values, at)


def disc(size=200, radius=50.0):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    return np.clip(radius - np.hypot(x - size / 2, y - size / 2) + 0.5, 0, 1).astype(np.float32)


def ramp(width=400, height=20):
    return np.tile(np.linspace(0, 1, width, dtype=np.float32), (height, 1))


def test_mask_shape_soft_threshold(algs):
    out = run(algs["mask_shape"], [ramp()], low=0.25, high=0.75)
    row = out[0]
    assert row[:90].max() == 0 and row[310:].min() == 1 and abs(row[200] - 0.5) < 0.02
    assert np.all(np.diff(row) >= 0)
    hard = run(algs["mask_shape"], [ramp()], low=0.5, high=0.5)
    assert set(np.unique(hard)) == {0.0, 1.0}


@pytest.mark.parametrize("grow", [12.0, -20.0])
def test_mask_shape_grows_and_shrinks_by_pixels(algs, grow):
    out = run(algs["mask_shape"], [disc()], grow=grow)
    radius = np.sqrt(out.sum() / np.pi)
    assert abs(radius - (50 + grow)) < 1.0


def test_mask_shape_feather_and_invert(algs):
    m = disc()
    out = run(algs["mask_shape"], [m], feather=5.0, invert=True)
    assert abs((1 - out).sum() - m.sum()) / m.sum() < 0.01  # blur keeps the area
    assert 0.3 < out[100, 150] < 0.7  # soft at the edge


def test_mask_shape_proxy_matches_full_resolution(algs):
    values = {"grow": 20.0, "feather": 8.0}
    full = run(algs["mask_shape"], [disc(400, 100.0)], 1.0, **values)
    proxy = run(algs["mask_shape"], [disc(100, 25.0)], 0.25, **values)
    assert np.abs(fields.resize(full, 100, 100) - proxy).mean() < 0.01


def test_contour_lines_have_pixel_widths(algs):
    out = run(algs["contours"], [ramp(400)], mode="lines", count=4, width=6.0, softness=0.5, smooth=0.0)
    row = out[10]
    on = row > 0.5
    starts = np.flatnonzero(on[1:] & ~on[:-1])
    assert len(starts) == 4  # levels at 0.125, 0.375, 0.625, 0.875
    assert abs(np.mean(np.abs(starts - np.array([50, 150, 250, 350]))) - 3) < 1.5
    assert abs(on.sum() / 4 - 6) < 1.5
    assert out[:, :30].max() == 0  # no level at 0, so no line at the left edge


def test_contour_lines_skip_a_flat_background(algs):
    out = run(algs["contours"], [disc()], count=5)
    assert out[:20, :20].max() == 0 and out[100, 100] == 0  # flat outside and inside
    assert out.max() > 0.9  # but lines on the edge ramp


def test_contour_bands_and_steps(algs):
    bands = run(algs["contours"], [ramp(400)], mode="bands", count=4, offset=0.0, softness=0.5, smooth=0.0)
    row = bands[10]
    assert row[20] == 0 and row[120] == 1 and row[220] == 0 and row[320] == 1
    steps = run(algs["contours"], [ramp(400)], mode="steps", count=4, offset=0.0, smooth=0.0)
    assert sorted(np.unique(steps[10]).tolist()) == [0.25, 0.5, 0.75, 1.0]


def test_contours_proxy_matches_full_resolution(algs):
    values = {"count": 3, "width": 12.0, "softness": 4.0}
    full = run(algs["contours"], [_bowl(400)], 1.0, **values)
    proxy = run(algs["contours"], [_bowl(100)], 0.25, **values)
    assert np.abs(fields.resize(full, 100, 100) - proxy).mean() < 0.02


def _bowl(size):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    return np.clip(np.hypot(x - size / 2, y - size / 2) / (size / 2), 0, 1).astype(np.float32)


@pytest.mark.parametrize("op,expected", [
    ("min", 0.2), ("max", 0.6), ("multiply", 0.12), ("screen", 0.68),
    ("add", 0.8), ("subtract", 0.0), ("difference", 0.4),
])
def test_mask_combine(algs, op, expected):
    a = np.full((4, 4), 0.2, np.float32)
    b = np.full((4, 4), 0.6, np.float32)
    assert np.allclose(run(algs["mask_combine"], [a, b], operation=op), expected)


def test_mask_combine_invert_and_clip(algs):
    a = np.full((4, 4), 0.9, np.float32)
    b = np.full((4, 4), 0.7, np.float32)
    assert np.allclose(run(algs["mask_combine"], [a, b], operation="min", invert_b=True), 0.3)
    assert np.allclose(run(algs["mask_combine"], [a, b], operation="add", clip=False), 1.6)
