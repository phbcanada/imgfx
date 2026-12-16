"""Tangent Flow."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def flow():
    a = algorithms.load_file(algorithms.default_algorithms_dir() / "tangent_flow.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


DEFAULTS = dict(direction="along", amount=1.0, blur=2.0, smooth=6.0, strength=4.0, threshold=0.05,
                reach=60.0, follow=1.0, base_angle=45.0)


def run(alg, image, scale=1.0, **values):
    return evaluate(alg, [image], {**DEFAULTS, **values}, scale)


def axis_degrees(field):
    """Screen directions as axes, in degrees counter-clockwise from the right, 0..180."""
    return np.degrees(np.arctan2(-field[..., 1], field[..., 0])) % 180


def axis_error(a, b):
    d = np.abs(a - b) % 180
    return np.minimum(d, 180 - d)


def vertical_step(h=96, w=128, at=40):
    img = np.zeros((h, w), np.float32)
    img[:, at:] = 1
    return img


def test_every_vector_has_the_length_amount_gives(flow):
    rng = np.random.default_rng(0)
    img = rng.random((64, 80)).astype(np.float32)
    out = run(flow, img, amount=2.0)
    assert out.shape == (64, 80, 2) and out.dtype == np.float32
    np.testing.assert_allclose(np.hypot(out[..., 0], out[..., 1]), 0.02 * 80, rtol=1e-4)


def test_follows_a_step_edge_and_across_turns_it(flow):
    img = vertical_step()
    along = axis_degrees(run(flow, img))
    across = axis_degrees(run(flow, img, direction="across"))
    assert axis_error(along[:, 36:44], 90).max() < 2      # at the edge: vertical
    assert axis_error(across[:, 36:44], 0).max() < 2      # across: horizontal


def test_edges_spread_into_flat_areas_then_give_way_to_the_base_angle(flow):
    img = vertical_step(h=64, w=400, at=40)
    a = axis_degrees(run(flow, img, reach=30.0, base_angle=20.0))
    assert axis_error(a[:, 60], 90).max() < 10          # 20 px from the edge: still the edge's
    assert axis_error(a[:, 380], 20).max() < 1           # far away: the base angle
    # In between it turns gradually: no jumps of more than a few degrees per pixel.
    row = a[32, 40:380]
    assert axis_error(row[1:], row[:-1]).max() < 5


def test_a_flat_image_points_at_the_base_angle(flow):
    a = axis_degrees(run(flow, np.full((40, 50), 0.3, np.float32), base_angle=-30.0))
    assert axis_error(a, 150).max() < 1e-3


def test_follow_edges_zero_ignores_edges(flow):
    a = axis_degrees(run(flow, vertical_step(), follow=0.0, base_angle=10.0))
    assert axis_error(a, 10).max() < 1e-3


def test_signs_follow_edge_flows_rule(flow):
    rng = np.random.default_rng(1)
    out = run(flow, rng.random((50, 60)).astype(np.float32))
    dx, dy = out[..., 0], out[..., 1]
    assert ((dx > 1e-6) | ((np.abs(dx) <= 1e-6) & (dy >= 0))).all()


def test_directions_agree_between_proxy_and_full_scale(flow):
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = (np.hypot(xx - 120, yy - 110) < 70).astype(np.float32)   # a disc: edges in every direction
    full = run(flow, img, 1.0)
    small = fields.resize(img, w // 2, h // 2)
    proxy = run(flow, small, 0.5)
    err = axis_error(axis_degrees(fields.resize(full, w // 2, h // 2)), axis_degrees(proxy))
    assert np.median(err) < 3 and np.percentile(err, 95) < 12


def test_transparent_pixels_lend_no_direction(flow):
    img = np.zeros((60, 120, 4), np.float32)
    img[:, :, 3] = 1
    img[:, 60:, 3] = 0                  # the right half is transparent: its edge doesn't count
    a = axis_degrees(run(flow, img, base_angle=0.0, reach=0.0))
    assert axis_error(a, 0).max() < 1e-3
