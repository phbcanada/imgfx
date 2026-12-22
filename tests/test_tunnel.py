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
    # Turned the same way round the tube (with the width down the tunnel, "each face"
    # stands the walls upright instead).
    for values in ({"mapping": "each face", "orientation": "across"},
                   {"mapping": "around", "tiles": 4.0, "repeat": "wrap"}):
        out = run(alg, img, sides=4, shading=0.5, **values)
        np.testing.assert_allclose(np.rot90(out)[off_corners], out[off_corners], atol=1e-4)


def test_travel_is_periodic(alg):
    img = noise(40, 60)
    np.testing.assert_allclose(run(alg, img, repeat="wrap", travel=1.0),
                               run(alg, img, repeat="wrap"), atol=1e-4)
    assert np.abs(run(alg, img, travel=0.5) - run(alg, img)).mean() > 0.05


def test_open_end_fades_to_the_image_mean(alg):
    img = noise(60, 60)
    out = run(alg, img, shading=0.0)
    np.testing.assert_allclose(out[29:31, 29:31].mean((0, 1)), img.mean((0, 1)), atol=0.05)
    fogged = run(alg, img, fog=1.0, fog_color=[1.0, 1.0, 1.0])
    np.testing.assert_allclose(fogged[29:31, 29:31], 1, atol=0.02)


def test_end_wall_shows_the_image_face_on(alg):
    # Field of view 90° on 40 px: the walls come into view at depth 1 (the canvas
    # corners) and Length 0.1 tube widths (0.2) puts the end at 1.2, where it shows the
    # image shrunk by 1.2.
    from imgfx import warp
    img = smooth(40, 40)
    out = run(alg, img, end="image", length=0.1, fov=90.0, shading=0.0)
    x = (np.arange(40, dtype=np.float32) + 0.5 - 20) * 1.2 + 20 - 0.5
    expect = warp.sample(img, x[None, :].repeat(40, 0), x[:, None].repeat(40, 1))
    np.testing.assert_allclose(out[8:32, 8:32], expect[8:32, 8:32], atol=1e-3)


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


def test_repeats_counts_copies_whatever_the_length(alg):
    # A vertical ramp, wrapped: along the middle row, from the canvas edge (where the
    # side wall comes into view) to the end wall, each copy runs from 1 down to 0.
    ramp = np.repeat(np.linspace(0, 1, 120, dtype=np.float32)[:, None, None], 180, axis=1).repeat(3, axis=2)
    for length, copies in ((1.0, 1), (1.0, 2), (3.0, 2), (1.0, 3)):
        out = run(alg, ramp, end="transparent", length=length, repeats=float(copies), repeat="wrap", shading=0.0,
                  orientation="across")
        row = out[60, :, :]
        wall = row[row[:, 3] == 1][:, 0]
        wall = wall[: np.flatnonzero(row[:, 3] < 1)[0]]  # left wall, up to the end wall
        assert wall[2] > 0.8  # the bottom of a copy at the canvas edge (wrap blends the very edge with the top)
        # Where one copy meets the next the ramp jumps back up (over a pixel or two
        # far away, where filtering spreads it).
        d = np.diff(wall)
        runs = np.split(d, np.flatnonzero(np.diff((d > 0.02).astype(int))) + 1)
        assert sum(r.sum() > 0.4 for r in runs if r[0] > 0.02) == copies - 1


def test_open_end_starts_with_a_whole_copy(alg):
    ramp = np.repeat(np.linspace(0, 1, 120, dtype=np.float32)[:, None, None], 180, axis=1).repeat(3, axis=2)
    for repeats in (1.0, 2.5):
        out = run(alg, ramp, repeats=repeats, repeat="wrap", shading=0.0, orientation="across")
        assert out[60, 2, 0] > 0.8


@pytest.mark.parametrize("repeat", ["mirror", "wrap"])
@pytest.mark.parametrize("repeats", [2.0, 2.5, 3.0, 4.0])
def test_end_does_not_change_the_walls(alg, repeat, repeats):
    img = noise(60, 90)
    walls = run(alg, img, end="open", repeats=repeats, repeat=repeat)
    hole = run(alg, img, end="transparent", repeats=repeats, repeat=repeat)
    closed = run(alg, img, end="image", repeats=repeats, repeat=repeat)
    wall = hole[..., 3] == 1
    assert wall.any() and not wall.all()
    np.testing.assert_allclose(hole[..., :3][wall], walls[wall], atol=1e-5)
    np.testing.assert_allclose(closed[wall], walls[wall], atol=1e-5)


def test_negative_travel_backs_out_of_the_mouth(alg):
    img = noise(60, 90)
    inside = run(alg, img, end="transparent", travel=0.0)
    np.testing.assert_allclose(inside[..., 3][:, [0, -1]], 1)  # at 0 the walls fill the frame
    out = run(alg, img, end="transparent", travel=-1.0)
    assert out[0, 0, 3] == 0 and out[-1, -1, 3] == 0  # outside the mouth: nothing
    assert (out[20:40, 30:60, 3] == 1).sum() > 50  # the tunnel's walls, seen through the mouth
    rim = out[..., 3][(out[..., 3] > 0) & (out[..., 3] < 1)]
    assert rim.size > 0  # the mouth's edge is anti-aliased
    dark = run(alg, img, end="open", travel=-1.0, fog_color=[1.0, 0.0, 0.0])
    np.testing.assert_allclose(dark[0, 0], [1, 0, 0], atol=1e-5)
    framed = run(alg, img, end="image", travel=-1.0)
    assert framed.shape == (60, 90, 3) and framed[0, 0].sum() > 0


def test_positive_travel_flies_toward_the_end(alg):
    img = noise(60, 90)
    near = run(alg, img, end="transparent", length=2.0, travel=0.0)
    far = run(alg, img, end="transparent", length=2.0, travel=1.0)
    assert (far[..., 3] < 1).sum() > 1.3 * (near[..., 3] < 1).sum()  # the end wall looms larger


@pytest.mark.parametrize("repeat", ["mirror", "wrap"])
def test_width_down_the_tunnel_reads_upright_on_both_side_walls(alg, repeat):
    # Red ramps along the image's width, green down its height. Each side wall shows
    # its copy upright (green grows downward) and unmirrored: the left edge of the
    # image toward the end on the right wall, toward the camera on the left wall.
    h, w = 120, 180
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([x / (w - 1), y / (h - 1), np.zeros_like(x)], axis=-1)
    out = run(alg, img, end="transparent", length=1.0, repeats=1.0, repeat=repeat, shading=0.0)
    row = out[h // 2, :, 0]
    assert np.all(np.diff(row[3:40]) > 0)  # left wall: x grows away from the camera
    assert np.all(np.diff(row[-40:-3]) > 0)  # right wall: x grows toward the camera
    for col in (3, w - 4):
        assert np.all(np.diff(out[h // 2 - 20:h // 2 + 20, col, 1]) > 0)  # upright
