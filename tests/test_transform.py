"""Transform: scale, rotate, translate and perspective tilt."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def alg():
    a = algorithms.load_file(algorithms.default_algorithms_dir() / "transform.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


def run(alg, image, at=1.0, **values):
    return evaluate(alg, [image], values, at)


def noise(h, w, c=3, seed=0):
    return np.random.default_rng(seed).random((h, w, c)).astype(np.float32)


def test_identity_changes_nothing(alg):
    img = noise(30, 40, 4)
    np.testing.assert_allclose(run(alg, img), img, atol=1e-5)
    np.testing.assert_allclose(run(alg, img, edges="mirror"), img, atol=1e-5)


def test_images_larger_than_one_remap_row(alg):
    # More pixels than OpenCV's remap takes in one row (32767): lookups must not be flattened into one.
    img = noise(300, 400, 4)
    np.testing.assert_allclose(run(alg, img), img, atol=1e-4)
    out = run(alg, img, rotate=30.0, scale=1.2)
    assert out.shape == img.shape and np.isfinite(out).all()


def test_rgb_gains_alpha_only_with_transparent_edges(alg):
    img = noise(20, 30)
    out = run(alg, img)
    assert out.shape == (20, 30, 4)
    np.testing.assert_allclose(out[..., 3], 1, atol=1e-5)
    assert run(alg, img, edges="clamp").shape == (20, 30, 3)
    assert run(alg, img[..., 0]).shape == (20, 30)


def test_translate_moves_by_a_fraction_of_the_canvas(alg):
    img = noise(40, 80, 4)
    out = run(alg, img, position=[0.5 + 10 / 80, 0.5 - 5 / 40])
    np.testing.assert_allclose(out[0:30, 10:], img[5:35, :70], atol=1e-5)
    assert np.all(out[:, :10] == 0) and np.all(out[35:] == 0)


def test_rotate_90_is_counter_clockwise(alg):
    img = noise(40, 40, 4)
    out = run(alg, img, rotate=90.0)
    np.testing.assert_allclose(out, np.rot90(img), atol=1e-4)


def test_flips_mirror_exactly(alg):
    img = noise(30, 40, 4)
    np.testing.assert_allclose(run(alg, img, flip_h=True), img[:, ::-1], atol=1e-5)
    np.testing.assert_allclose(run(alg, img, flip_v=True), img[::-1], atol=1e-5)
    np.testing.assert_allclose(run(alg, img, flip_h=True, flip_v=True), img[::-1, ::-1], atol=1e-5)
    assert run(alg, img[..., 0], flip_h=True, edges="clamp").shape == (30, 40)


def test_flip_comes_before_rotate(alg):
    img = noise(40, 40, 4)
    out = run(alg, img, flip_h=True, rotate=90.0)
    np.testing.assert_allclose(out, np.rot90(img[:, ::-1]), atol=1e-4)


def test_flip_with_shrinking_and_tilt_matches_unflipped_mirror(alg):
    # The filtered path (footprints larger than a pixel) works with mirrored derivatives.
    img = noise(60, 60, 4)
    out = run(alg, img, flip_h=True, scale=0.3, yaw=0.0)
    ref = run(alg, img[:, ::-1].copy(), scale=0.3)
    np.testing.assert_allclose(out, ref, atol=1e-4)


def test_shrinking_averages_and_keeps_coverage(alg):
    img = np.zeros((64, 64, 3), np.float32)
    img[:, ::2] = 1  # one-pixel stripes: point sampling would alias
    out = run(alg, img, scale=0.25)
    middle = out[28:36, 28:36]
    np.testing.assert_allclose(middle[..., :3], 0.5, atol=0.05)
    np.testing.assert_allclose(middle[..., 3], 1, atol=1e-5)
    assert out[..., 3].sum() == pytest.approx(16 * 16, rel=0.02)


def test_pitch_makes_the_top_narrower_than_the_bottom(alg):
    img = np.ones((100, 100, 3), np.float32)
    out = run(alg, img, pitch=40.0, scale=0.6)
    alpha = out[..., 3]
    rows = np.flatnonzero(alpha.max(axis=1) > 0.5)
    top, bottom = alpha[rows[2]].sum(), alpha[rows[-3]].sum()
    assert top < bottom * 0.9
    yawed = run(alg, img, yaw=40.0, scale=0.6)[..., 3]
    cols = np.flatnonzero(yawed.max(axis=0) > 0.5)
    assert yawed[:, cols[-3]].sum() < yawed[:, cols[2]].sum() * 0.9  # right edge away


def test_beyond_the_horizon_is_empty(alg):
    img = np.ones((60, 60, 3), np.float32)
    out = run(alg, img, pitch=80.0, scale=2.0, edges="wrap")
    assert np.all(out[0] == 0)  # the plane's far side is behind the camera
    assert np.all(out[-1] > 0.99)


def test_proxy_matches_full_resolution(alg):
    y, x = np.mgrid[0:400, 0:400].astype(np.float32)
    img = np.repeat((0.5 + 0.4 * np.sin(x / 9) * np.cos(y / 13))[..., None], 3, axis=2)
    values = {"scale": 0.7, "rotate": 25.0, "pitch": 30.0, "yaw": -20.0, "position": [0.45, 0.55]}
    full = run(alg, img, **values)
    proxy = run(alg, fields.resize(img, 100, 100), 0.25, **values)
    diff = np.abs(fields.resize(full, 100, 100) - proxy)
    assert diff.mean() < 0.02
