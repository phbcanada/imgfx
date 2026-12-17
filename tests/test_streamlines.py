"""imgfx.streamlines.trace_even: evenly spaced streamlines traced one at a time."""

import numpy as np
from scipy.spatial import cKDTree

from imgfx import streamlines


def swirl(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.sin(xx / 60) + np.cos(yy / 45)
    return np.stack([np.cos(a), np.sin(a)], -1).astype(np.float32)


def test_straight_field_gives_parallel_lines_spacing_apart():
    f = np.zeros((240, 300, 2), np.float32)
    f[..., 0] = 2
    ids, t, x, y = streamlines.trace_even(f, 14.0, 5)
    rows = np.unique(np.round(y))
    assert len(np.unique(ids)) == len(rows)
    np.testing.assert_allclose(np.diff(rows), 14)
    # Each line crosses the canvas.
    for i in np.unique(ids):
        xs = x[ids == i]
        assert xs.min() < 1 and xs.max() > 298


def test_lines_keep_apart_where_they_bend():
    spacing = 10.0
    ids, t, x, y = streamlines.trace_even(swirl(300, 300), spacing, 1)
    tree = cKDTree(np.stack([x, y], 1))
    for i, j in tree.query_pairs(0.5 * spacing - 0.6):
        assert ids[i] == ids[j]
    # And cover the canvas evenly: no pixel much further than the spacing from a line.
    gy, gx = np.mgrid[5:295:3, 5:295:3]
    d, _ = tree.query(np.stack([gx.ravel(), gy.ravel()], 1))
    assert d.max() < 1.2 * spacing


def test_points_step_along_each_line_in_order_of_t():
    ids, t, x, y = streamlines.trace_even(swirl(200, 200), 8.0, 2)
    for i in np.unique(ids)[:50]:
        m = ids == i
        order = np.argsort(t[m])
        steps = np.hypot(np.diff(x[m][order]), np.diff(y[m][order]))
        np.testing.assert_allclose(steps, streamlines.STEP, atol=0.05)
        assert np.all(np.diff(t[m][order]) == streamlines.STEP)


def test_the_same_seed_gives_the_same_lines():
    f = swirl(150, 180)
    a = streamlines.trace_even(f, 9.0, 3)
    b = streamlines.trace_even(f, 9.0, 3)
    c = streamlines.trace_even(f, 9.0, 4)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)
    assert len(a[0]) != len(c[0]) or not np.array_equal(a[2], c[2])
