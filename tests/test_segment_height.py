"""Segment Height: a dome over each segment, blended by a weighted average where they overlap."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.filters import label_geometry
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("segment_height", "voronoi"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def voronoi(algs, size, spacing=600.0, seed=3):
    return evaluate(algs["voronoi"], [np.ones((size, size), np.float32)], {"spacing": spacing, "seed": seed},
                    1.0, spatial=size / 4000)


def height(algs, labels, **values):
    return evaluate(algs["segment_height"], [labels], values, 1.0)


def test_one_segment_peaks_at_its_centre(algs):
    labels = np.ones((101, 101), np.int32)
    out = height(algs, labels)
    assert out[50, 50] == pytest.approx(1, abs=1e-3)
    assert out[50, 0] < out[50, 25] < out[50, 50]
    assert 0 <= out.min() and out.max() <= 1


def test_two_halves_meet_in_a_symmetric_valley(algs):
    labels = np.ones((60, 120), np.int32)
    labels[:, 60:] = 2
    out = height(algs, labels)
    np.testing.assert_allclose(out, out[:, ::-1], atol=3e-3)
    row = out[30]
    assert row[30] == pytest.approx(1, abs=1e-3) and row[90] == pytest.approx(1, abs=1e-3)
    assert row[59] < row[45] < row[30]


def test_every_cell_peaks_whatever_its_size_and_nothing_is_left_uncovered(algs):
    labels = voronoi(algs, 400)
    out = height(algs, labels)
    area, cx, cy = label_geometry(labels)
    for i in np.flatnonzero(area > 400):
        assert out[int(round(cy[i])), int(round(cx[i]))] > 0.95
    assert out.min() > 0.05  # no pixel outside every dome


def test_surface_has_no_steps(algs):
    # At twice the resolution a smooth surface changes half as much per pixel; a step wouldn't.
    def biggest_step(size):
        out = height(algs, voronoi(algs, size), overlap=1.3)
        return max(np.abs(np.diff(out, axis=0)).max(), np.abs(np.diff(out, axis=1)).max())
    assert biggest_step(800) < 0.65 * biggest_step(400)


def test_more_overlap_makes_shallower_valleys(algs):
    labels = voronoi(algs, 300)
    assert height(algs, labels, overlap=1.6).mean() > height(algs, labels, overlap=1.1).mean()


def test_invert(algs):
    labels = voronoi(algs, 200)
    np.testing.assert_allclose(height(algs, labels, invert=True), 1 - height(algs, labels), atol=1e-6)


def test_proxy_matches_full_resolution(algs):
    labels = voronoi(algs, 400)
    full = height(algs, labels)
    proxy = evaluate(algs["segment_height"], [fields.resize(labels, 100, 100)], {}, 0.25)
    diff = np.abs(fields.resize(full, 100, 100) - proxy)
    assert diff.mean() < 0.02
