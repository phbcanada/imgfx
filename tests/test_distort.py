"""Distortions: Refract, Smear, Swirl Field."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("refract", "displace", "smear", "swirl_field"):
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


def horizontal_field(h, w, length):
    f = np.zeros((h, w, 2), np.float32)
    f[..., 0] = length
    return f


def test_smear_without_a_field_changes_nothing(algs):
    img = np.random.default_rng(0).random((20, 30, 4)).astype(np.float32)
    np.testing.assert_allclose(run(algs["smear"], [img, np.zeros((20, 30, 2), np.float32)]), img)
    np.testing.assert_allclose(run(algs["smear"], [img, horizontal_field(20, 30, 5)], amount=0.0), img)


def test_smear_along_stripes_keeps_them_and_across_averages_them(algs):
    img = np.zeros((40, 60, 3), np.float32)
    img[::4] = 1  # horizontal lines
    along = run(algs["smear"], [img, horizontal_field(40, 60, 20)])
    np.testing.assert_allclose(along, img, atol=1e-6)
    across = np.zeros((40, 60, 2), np.float32)
    across[..., 1] = 20
    out = run(algs["smear"], [img, across])
    assert np.abs(out[8:-8] - 0.25).max() < 0.1  # lines were 0 or 1


def test_smear_follows_a_field_whose_sign_flips(algs):
    rng = np.random.default_rng(1)
    img = rng.random((30, 200, 3)).astype(np.float32)
    steady = horizontal_field(30, 200, 30)
    flipping = steady.copy()
    flipping[:, (np.arange(200) // 7) % 2 == 1] *= -1
    a = run(algs["smear"], [img, steady])
    b = run(algs["smear"], [img, flipping])
    assert np.abs(a - b)[:, 20:-20].mean() < 0.01


def test_smear_trail_streaks_in_the_direction_of_the_field(algs):
    img = np.zeros((11, 60, 4), np.float32)
    img[5, 20] = 1
    out = run(algs["smear"], [img, horizontal_field(11, 60, 20)], shape="trail")
    assert out[5, 30, 3] > 0 and out[5, 10, 3] == 0
    assert (out[..., :3] <= out[..., 3:4] + 1e-6).all()


def test_smear_looks_the_same_at_proxy_and_full_resolution(algs):
    img = waves(400, 40)
    y, x = np.mgrid[0:400, 0:400].astype(np.float32) - 200
    swirl = np.stack([-y, x], axis=-1) * np.float32(0.15)  # around the centre, 0.15 px per px from it
    values = {"amount": 1.0, "samples": 16, "falloff": "linear"}
    full = run(algs["smear"], [img, swirl], **values)
    proxy = run(algs["smear"], [fields.resize(img, 100, 100), fields.resize(swirl, 100, 100)], 0.25, **values)
    diff = np.abs(fields.resize(full, 100, 100) - proxy)
    assert diff.mean() < 0.01 and np.percentile(diff, 99) < 0.04


def square_mask(size, half, cx=None, cy=None):
    m = np.zeros((size, size), np.float32)
    cx, cy = (size // 2 if cx is None else cx), (size // 2 if cy is None else cy)
    m[cy - half:cy + half + 1, cx - half:cx + half + 1] = 1
    return m


def test_swirl_field_is_zero_without_twirl_or_pinch_or_features(algs):
    m = square_mask(51, 5)
    assert not run(algs["swirl_field"], [m], twirl=0.0, pinch=0.0).any()
    assert not run(algs["swirl_field"], [np.zeros((20, 20), np.float32)]).any()
    assert not run(algs["swirl_field"], [m], min_size=100 * 30 / 51).any()  # 30 px; the square is 11 px: too small


def test_swirl_field_turns_content_counter_clockwise_exactly(algs):
    m = square_mask(101, 5)
    img = np.zeros((101, 101, 3), np.float32)
    img[50, 70] = 1  # 20 px right of the centre
    field = run(algs["swirl_field"], [m], twirl=90.0, reach=10.0, falloff="none")
    out = run(algs["displace"], [img, field])
    assert np.unravel_index(out[..., 0].argmax(), out.shape[:2]) == (30, 50)  # now 20 px above it
    assert out[30, 50, 0] == pytest.approx(1, abs=1e-4)


def test_swirl_field_pinch_pulls_in_and_bulge_pushes_out(algs):
    m = square_mask(101, 5)
    pinch = run(algs["swirl_field"], [m], twirl=0.0, pinch=0.5, reach=5.0)
    bulge = run(algs["swirl_field"], [m], twirl=0.0, pinch=-0.5, reach=5.0)
    # Right of the centre: pinch shows content from further out (offset points inwards).
    assert pinch[50, 60, 0] < 0 and bulge[50, 60, 0] > 0
    assert pinch[50, 50:].any() and not pinch[50, 90:].any()  # nothing beyond the reach


def test_swirl_field_takes_labels_and_swirls_each_segment(algs):
    ids = np.zeros((60, 120), np.int32)
    ids[:, 60:] = 2
    ids[:, :60] = 1
    field = run(algs["swirl_field"], [ids], reach=0.5, falloff="linear")
    # Two centres, at x = 29.5 and 89.5: the field there is zero, and mirrored around each.
    assert np.abs(field[30, 29:31]).max() < 1 and np.abs(field[30, 89:91]).max() < 1
    np.testing.assert_allclose(field[:, :60], field[:, 60:], atol=1e-4)


def test_swirl_field_looks_the_same_at_proxy_and_full_resolution(algs):
    m = np.maximum(square_mask(400, 30, 120, 150), square_mask(400, 20, 280, 260))
    values = {"twirl": 120.0, "pinch": 0.3, "reach": 3.0}
    full = run(algs["swirl_field"], [m], **values)
    proxy = run(algs["swirl_field"], [fields.resize(m, 100, 100)], 0.25, **values)
    diff = np.abs(fields.resize(full, 100, 100) - proxy)  # in proxy pixels
    assert diff.mean() < 0.1 and np.percentile(diff, 99) < 1.0
