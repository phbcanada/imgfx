"""Tunnel: the image tiled over an n-sided tube seen from inside."""

import cv2
import numpy as np
import pytest

from imgfx import algorithms
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def alg():
    a = algorithms.load_file(algorithms.default_algorithms_dir() / "tunnel.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


def run(alg, image, at=1.0, **values):
    return evaluate(alg, [image], values, at)


def noise(h, w, c=3, seed=0):
    return np.random.default_rng(seed).random((h, w, c)).astype(np.float32)


def smooth(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack([np.sin(x / 9) * 0.5 + 0.5, np.cos(y / 13) * 0.5 + 0.5, (x + y) / (h + w)], axis=-1)


def test_output_types(alg):
    img = noise(30, 40)
    assert run(alg, img).shape == (30, 40, 3)
    assert run(alg, noise(30, 40, 4)).shape == (30, 40, 4)
    assert run(alg, img[..., 0]).shape == (30, 40)
    assert run(alg, img, end="image").shape == (30, 40, 3)
    out = run(alg, img, end="transparent")
    assert out.shape == (30, 40, 4) and np.isfinite(out).all()
    assert run(alg, img[..., 0], end="transparent").shape == (30, 40)


def test_square_tube_is_symmetric(alg):
    img = noise(40, 40)
    y, x = np.mgrid[0:40, 0:40]
    off_corners = (x != y) & (x != 39 - y)  # rays on the diagonals hit two walls at once
    for values in ({"mapping": "each face"}, {"mapping": "around", "tiles": 4.0, "repeat": "wrap"}):
        out = run(alg, img, sides=4, shading=0.5, **values)
        np.testing.assert_allclose(np.rot90(out)[off_corners], out[off_corners], atol=1e-4)


def test_travel_is_periodic(alg):
    img = noise(40, 60)
    np.testing.assert_allclose(run(alg, img, repeat="wrap", travel=1.0),
                               run(alg, img, repeat="wrap"), atol=1e-4)
    np.testing.assert_allclose(run(alg, img, travel=2.0), run(alg, img), atol=1e-4)
    assert np.abs(run(alg, img, travel=0.5) - run(alg, img)).mean() > 0.05


def test_open_end_fades_to_the_image_mean(alg):
    img = noise(60, 60)
    out = run(alg, img, shading=0.0)
    np.testing.assert_allclose(out[29:31, 29:31].mean((0, 1)), img.mean((0, 1)), atol=0.05)
    fogged = run(alg, img, fog=1.0, fog_color=[1.0, 1.0, 1.0])
    np.testing.assert_allclose(fogged[29:31, 29:31], 1, atol=0.02)


def test_end_wall_filling_the_view_shows_the_image(alg):
    # Field of view 90° on 40 px: the end wall at 1 (Length 0.5 tube widths) spans the canvas exactly.
    img = smooth(40, 40)
    out = run(alg, img, end="image", length=0.5, fov=90.0, shading=0.0)
    np.testing.assert_allclose(out, img, atol=1e-4)


def test_transparent_end_leaves_a_hole(alg):
    img = noise(40, 60)
    out = run(alg, img, end="transparent", length=2.0)
    assert out[20, 30, 3] == 0 and np.all(out[20, 30] == 0)
    assert out[0, 0, 3] == pytest.approx(1)
    assert np.all(out[..., :3] <= out[..., 3:] + 1e-5)  # premultiplied
    rim = out[..., 3][(out[..., 3] > 0) & (out[..., 3] < 1)]
    assert rim.size > 0  # anti-aliased


def test_proxy_matches_full_render(alg):
    img = smooth(160, 240)
    values = {"sides": 5, "vanishing": [0.6, 0.45], "off_centre": 0.3, "end": "image", "length": 3.0}
    full = run(alg, img, **values)
    proxy = run(alg, cv2.resize(img, (120, 80), interpolation=cv2.INTER_AREA), at=0.5, **values)
    small = cv2.resize(full, (120, 80), interpolation=cv2.INTER_AREA)
    assert np.abs(small - proxy).mean() < 0.02


def test_once_shows_the_image_once_per_wall(alg):
    # A vertical ramp: with Along "once" each wall runs from the bottom row (nearest
    # the camera) to the top row (at the end wall), however long the tube.
    ramp = np.repeat(np.linspace(0, 1, 60, dtype=np.float32)[:, None, None], 90, axis=1).repeat(3, axis=2)
    for length in (1.0, 5.0):
        out = run(alg, ramp, along="once", end="transparent", length=length, shading=0.0, sides=4)
        walls = out[out[..., 3] == 1][:, 0]  # the end is a transparent hole: opaque pixels are walls
        # A long tube's far end is a few pixels wide, so the top rows are averaged there.
        assert walls.min() < 0.25 and walls.max() > 0.9
    assert np.abs(run(alg, ramp, along="once", length=1.0) - run(alg, ramp, along="once", length=3.0)).mean() > 0.05


def test_once_with_an_open_end_stops_the_walls_there(alg):
    img = noise(40, 60)
    out = run(alg, img, along="once", length=2.0)
    assert out.shape == (40, 60, 4)
    assert out[20, 30, 3] == 0 and out[0, 0, 3] == pytest.approx(1)
    assert run(alg, img, along="once", end="image").shape == (40, 60, 3)
