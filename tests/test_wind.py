"""Wind Field."""

import numpy as np
import pytest

from imgfx import algorithms, noise
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def wind():
    a = algorithms.load_file(algorithms.default_algorithms_dir() / "wind_field.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


def run(alg, guide, scale=1.0, **values):
    return evaluate(alg, [guide], values, scale)


def flat(h, w):
    return np.full((h, w), 0.5, np.float32)


def angles(field):
    """Screen directions in degrees, counter-clockwise from the right."""
    return np.degrees(np.arctan2(-field[..., 1], field[..., 0]))


def test_parallel_wind_has_direction_and_length(wind):
    out = run(wind, flat(100, 200), direction=90.0, amount=5.0)
    assert out.shape == (100, 200, 2) and out.dtype == np.float32
    np.testing.assert_allclose(out[..., 0], 0, atol=1e-4)
    np.testing.assert_allclose(out[..., 1], -10, atol=1e-4)  # up, 5 % of 200 px


def test_spread_fans_out_across_the_canvas(wind):
    out = run(wind, flat(201, 301), direction=0.0, spread=60.0)
    a = angles(out)
    # Rays at the two ends of the upwind (left) edge differ by the spread, symmetric
    # about the direction; further downwind the fan is narrower.
    assert a[0, 0] == pytest.approx(30, abs=0.5)
    assert a[200, 0] == pytest.approx(-30, abs=0.5)
    assert a[100, 150] == pytest.approx(0, abs=0.5)
    assert 10 < a[0, 300] < 25
    assert np.allclose(np.hypot(out[..., 0], out[..., 1]), 3.01, atol=1e-3)  # even length
    # Converging: the same fan mirrored, at the downwind edge, still blowing right.
    conv = angles(run(wind, flat(201, 301), direction=0.0, spread=-60.0))
    assert conv[0, 300] == pytest.approx(-30, abs=0.5)
    assert conv[200, 300] == pytest.approx(30, abs=0.5)


@pytest.mark.parametrize("direction", [0.0, 90.0, 30.0, -135.0])
def test_the_source_is_outside_the_canvas_at_any_spread(wind, direction):
    out = run(wind, flat(120, 300), direction=direction, spread=170.0)
    a = np.radians(direction)
    # Every ray has a positive component along the wind: the source is behind the canvas.
    assert (out[..., 0] * np.cos(a) - out[..., 1] * np.sin(a) > 0).all()


def test_turbulence_turns_by_about_the_set_angle(wind):
    out = run(wind, flat(300, 300), turbulence=40.0, gust_size=10.0, follow=0.0)
    a = angles(out)
    assert np.allclose(np.hypot(out[..., 0], out[..., 1]), 3.0, atol=1e-3)
    assert 0.8 < np.mean(np.abs(a) < 40) < 0.995
    assert np.abs(a).max() > 20
    other = angles(run(wind, flat(300, 300), turbulence=40.0, gust_size=10.0, follow=0.0, seed=7))
    assert not np.allclose(a, other)


def test_turbulence_matches_between_proxy_and_full_render(wind):
    full = angles(run(wind, flat(400, 400), turbulence=60.0, gust_size=20.0))
    proxy = angles(run(wind, flat(200, 200), scale=0.5, turbulence=60.0, gust_size=20.0))
    assert np.abs(full[1::2, 1::2] - proxy).mean() < 1.0


def test_follow_edges_slides_along_an_edge(wind):
    # A diagonal step edge; wind blowing right is turned along the edge, still to the right.
    y, x = np.mgrid[0:200, 0:200]
    guide = (x + y > 200).astype(np.float32)
    out = run(wind, guide, follow=1.0, strength=20.0, smooth=4.0)
    on = angles(out)[100, 100]
    assert on == pytest.approx(45, abs=3)  # along the edge (up-right on screen), not across it
    assert out[100, 100, 0] > 0
    far = angles(out)[20, 20]
    assert far == pytest.approx(0, abs=1)   # flat area: straight wind
    off = run(wind, guide, follow=0.0)
    np.testing.assert_allclose(angles(off), 0, atol=1e-4)


def test_head_on_edge_splits_the_flow(wind):
    guide = np.zeros((100, 100), np.float32)
    guide[:, 50:] = 1  # vertical edge, wind blowing straight at it
    out = run(wind, guide, follow=1.0, strength=20.0, smooth=2.0)
    assert np.hypot(*out[50, 50]) < 0.2 * np.hypot(*out[50, 5])


def test_fbm_canvas_is_normalised():
    n = noise.fbm_canvas(512, 256, 0.1, 3, 0.5, 1)
    assert n.shape == (256, 512) and n.dtype == np.float32
    assert 0.6 < n.std() < 1.4


def test_curl_turbulence_adds_divergence_free_swirls(wind):
    plain = run(wind, flat(300, 300), follow=0.0, amount=2.0)
    out = run(wind, flat(300, 300), turbulence=60.0, style="curl", gust_size=20.0, detail=3, follow=0.0,
              amount=2.0)
    swirl = out - plain
    speed = np.hypot(swirl[..., 0], swirl[..., 1])
    assert speed.mean() == pytest.approx(np.hypot(*plain[0, 0]), rel=1e-3)  # 60: as fast as the wind
    # Divergence-free, up to interpolation (2 % of its rotation), unlike Turn's field.
    def divergence(f):
        return np.abs(np.gradient(f[..., 0], axis=1) + np.gradient(f[..., 1], axis=0))[2:-2, 2:-2].mean()

    def rotation(f):
        return np.abs(np.gradient(f[..., 1], axis=1) - np.gradient(f[..., 0], axis=0))[2:-2, 2:-2].mean()

    assert divergence(swirl) < 0.03 * rotation(swirl)
    turned = run(wind, flat(300, 300), turbulence=60.0, gust_size=20.0, detail=3, follow=0.0, amount=2.0)
    assert divergence(turned) > 0.3 * rotation(turned)


def test_curl_turbulence_matches_between_proxy_and_full_render(wind):
    values = dict(turbulence=90.0, style="curl", gust_size=20.0, detail=3, follow=0.0)
    full = run(wind, flat(400, 400), **values)
    proxy = run(wind, flat(200, 200), scale=0.5, **values)
    # Offsets are in pixels at their own scale: the proxy's are half as long.
    down = full.reshape(200, 2, 200, 2, 2).mean(axis=(1, 3))  # pixel centres as the proxy's
    err = np.abs(down / 2 - proxy).mean()
    assert err < 0.05 * np.abs(proxy).mean()


def test_curl_turbulence_keeps_its_speed_through_follow_edges(wind):
    values = dict(turbulence=60.0, style="curl", gust_size=20.0, strength=20.0)
    free = run(wind, flat(200, 200), follow=0.0, **values)
    followed = run(wind, flat(200, 200), follow=1.0, **values)  # a flat guide: nothing to follow
    np.testing.assert_allclose(followed, free, atol=1e-4)
