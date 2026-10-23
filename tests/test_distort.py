"""Distortions: Refract, Smear, Swirl Field."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("refract", "displace"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def run(alg, inputs, scale=1.0, **values):
    return evaluate(alg, inputs, values, scale)


def x_ramp_image(h, w):
    """rgb whose every channel is the pixel's x coordinate: sampling it returns where a lookup landed."""
    return np.repeat(np.tile(np.arange(w, dtype=np.float32), (h, 1))[..., None], 3, axis=2)


def bump(size, radius):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    return (np.clip(1 - np.hypot(x - size / 2, y - size / 2) / radius, 0, 1) ** 0.5).astype(np.float32)


def gaussian_bump(size, sigma):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    return np.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / (2 * sigma * sigma)).astype(np.float32)


def waves(size, period):
    """Smooth rgb stripes, coarse enough to survive a 4x reduction."""
    x = np.arange(size, dtype=np.float32)
    row = 0.5 + 0.4 * np.sin(2 * np.pi * x / period)
    return np.repeat(np.tile(row, (size, 1))[..., None], 3, axis=2)


def stripes(size, period):
    img = np.zeros((size, size, 3), np.float32)
    img[:, ::period] = 1
    img[:, 1::period] = 1
    return img


def test_refract_through_flat_glass_changes_nothing(algs):
    img = np.random.default_rng(0).random((30, 40, 4)).astype(np.float32)
    out = run(algs["refract"], [img, np.full((30, 40), 0.7, np.float32)], height=50.0, depth=80.0)
    np.testing.assert_allclose(out, img, atol=1e-5)


def test_refract_through_a_slope_shifts_by_snells_law(algs):
    h, w = 20, 200
    surface = np.tile(np.linspace(0, 1, w, dtype=np.float32), (h, 1))
    height, depth, ior = 100.0, 50.0, 1.5
    out = run(algs["refract"], [x_ramp_image(h, w), surface], height=height, depth=depth, ior=ior, smooth=0.0)
    slope = height / (w - 1)
    incidence = np.arctan(slope)
    bent = incidence - np.arcsin(np.sin(incidence) / ior)
    x0 = 60
    travel = depth + height * x0 / (w - 1)
    assert out[10, x0, 0] == pytest.approx(x0 + travel * np.tan(bent), abs=0.05)


def test_refract_a_bump_magnifies_and_a_dent_shrinks(algs):
    img, surface = stripes(200, 10), bump(200, 60)

    def lines(out):  # stripes crossing the middle row near the centre
        row = out[100, 70:130, 0] > 0.5
        return int(np.count_nonzero(np.diff(row.astype(int)) == 1))

    seen = lines(img)
    assert lines(run(algs["refract"], [img, surface], height=40.0)) < seen
    assert lines(run(algs["refract"], [img, surface], height=-40.0)) > seen


def test_refract_dispersion_splits_colours_and_keeps_alpha_valid(algs):
    img = np.zeros((120, 120, 4), np.float32)
    img[:, 58:62] = (1, 1, 1, 1)
    img[:, 62:70] = (0.25, 0.25, 0.25, 0.25)  # translucent white
    surface = np.tile(np.linspace(0, 1, 120, dtype=np.float32), (120, 1)) ** 2
    out = run(algs["refract"], [img, surface], height=60.0, dispersion=0.1, smooth=0.0)
    r, b = out[60, :, 0], out[60, :, 2]
    assert np.argmax(r) != np.argmax(b)
    assert (out[..., :3] <= out[..., 3:4] + 1e-5).all()
    plain = run(algs["refract"], [img, surface], height=60.0, smooth=0.0)
    np.testing.assert_allclose(plain[..., 0], plain[..., 2])


def test_refract_looks_the_same_at_proxy_and_full_resolution(algs):
    img, surface = waves(400, 40), gaussian_bump(400, 70)
    values = {"height": 60.0, "depth": 150.0, "smooth": 4.0, "dispersion": 0.03}
    full = run(algs["refract"], [img, surface], **values)
    proxy = run(algs["refract"], [fields.resize(img, 100, 100), fields.resize(surface, 100, 100)], 0.25, **values)
    diff = np.abs(fields.resize(full, 100, 100) - proxy)
    assert diff.mean() < 0.015 and np.percentile(diff, 99) < 0.05
