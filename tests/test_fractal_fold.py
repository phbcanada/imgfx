"""Fractal Fold: kaleidoscopic IFS remapping."""

import cv2
import numpy as np
import pytest

from imgfx import algorithms
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def alg():
    a = algorithms.load_file(algorithms.default_algorithms_dir() / "fractal_fold.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


def run(alg, image, at=1.0, **values):
    return evaluate(alg, [image], values, at)


def noise(h, w, c=3, seed=0):
    return np.random.default_rng(seed).random((h, w, c)).astype(np.float32)


def smooth(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack([np.sin(x / 9) * 0.5 + 0.5, np.cos(y / 13) * 0.5 + 0.5, (x + y) / (h + w)], axis=-1)


def test_zero_iterations_give_the_image_back(alg):
    img = noise(30, 40, 4)
    np.testing.assert_allclose(run(alg, img, iterations=0), img, atol=1e-5)
    np.testing.assert_allclose(run(alg, img, iterations=0, center=[0.3, 0.7], pivot=[0.1, 0.2]), img, atol=1e-5)


def test_mirror_x_reflects_the_left_half(alg):
    img = noise(30, 40)
    out = run(alg, img, fold="mirror x", iterations=1, scale=1.0)
    np.testing.assert_allclose(out[:, 20:], img[:, 20:], atol=1e-5)
    np.testing.assert_allclose(out[:, :20], img[:, 20:][:, ::-1], atol=1e-5)
    # Folding again changes nothing more.
    np.testing.assert_allclose(run(alg, img, fold="mirror x", iterations=5, scale=1.0), out, atol=1e-5)


def test_wedge_has_the_chosen_symmetry(alg):
    img = noise(40, 40)
    out = run(alg, img, fold="wedge", symmetry=4, iterations=3, scale=1.5, rotate=17.0, pivot=[0.8, 0.4])
    np.testing.assert_allclose(np.rot90(out), out, atol=1e-4)
    np.testing.assert_allclose(out[:, ::-1], out, atol=1e-4)  # each wedge is mirrored about its middle


def test_triangle_and_mirror_xy_are_symmetric(alg):
    img = noise(40, 40)
    xy = run(alg, img, fold="mirror xy", iterations=1, scale=1.0)
    np.testing.assert_allclose(xy[:, ::-1], xy, atol=1e-5)
    np.testing.assert_allclose(xy[::-1], xy, atol=1e-5)
    tri = run(alg, img, fold="triangle", iterations=3)
    assert tri.shape == img.shape and np.isfinite(tri).all()


def test_types_are_kept(alg):
    assert run(alg, noise(20, 30, 4)).shape == (20, 30, 4)
    assert run(alg, noise(20, 30)[..., 0]).shape == (20, 30)


def test_small_image_size_is_filtered(alg):
    img = noise(60, 60, seed=3)
    out = run(alg, img, iterations=2, image_size=0.15, edges="wrap")
    assert np.isfinite(out).all()
    # Averaged over many source pixels, the result is much flatter than the noise.
    assert out.std() < 0.5 * img.std()


def test_proxy_matches_full_render(alg):
    full_img = smooth(200, 300)
    half_img = cv2.resize(full_img, (150, 100), interpolation=cv2.INTER_AREA)
    values = dict(fold="wedge", symmetry=5, iterations=4, scale=1.7, rotate=25.0, pivot=[0.7, 0.4])
    full = run(alg, full_img, **values)
    half = run(alg, half_img, at=0.5, **values)
    shrunk = cv2.resize(full, (150, 100), interpolation=cv2.INTER_AREA)
    assert np.abs(half - shrunk).mean() < 0.03
