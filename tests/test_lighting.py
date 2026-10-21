import numpy as np
import pytest

from imgfx import algorithms
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def lighting():
    alg = algorithms.load_file(algorithms.default_algorithms_dir() / "lighting.py")
    assert isinstance(alg, algorithms.Algorithm), getattr(alg, "message", alg)
    return alg


def two_tone(dark=0.02, bright=0.7, size=200):
    """Left half dark, right half bright, with a little texture."""
    rng = np.random.default_rng(0)
    img = np.empty((size, size, 3), np.float32)
    img[:, : size // 2] = dark
    img[:, size // 2 :] = bright
    img *= 1 + 0.05 * rng.standard_normal((size, size, 1)).astype(np.float32)
    return img


def run(alg, img, **values):
    return evaluate(alg, [img], values, scale=1.0)


def test_defaults_are_identity(lighting):
    img = two_tone()
    np.testing.assert_allclose(run(lighting, img), img)


def test_exposure_is_a_multiply_in_stops(lighting):
    img = two_tone()
    np.testing.assert_allclose(run(lighting, img, exposure=1.0), img * 2, rtol=1e-6)
    np.testing.assert_allclose(run(lighting, img, exposure=-2.0), img / 4, rtol=1e-6)


def test_rgba_input_gives_rgb_output(lighting):
    img = np.concatenate([two_tone(), np.ones((200, 200, 1), np.float32)], axis=2)
    assert run(lighting, img, shadows=50).shape == (200, 200, 3)


def middles(out, img):
    """Gain (output / input) in the middle of each half, away from the edge."""
    ratio = out / img
    return ratio[50:150, 20:60].mean(), ratio[50:150, 140:180].mean()


def test_shadows_lift_dark_areas_much_more_than_bright(lighting):
    img = two_tone()
    dark_gain, bright_gain = middles(run(lighting, img, shadows=100), img)
    assert dark_gain > 3.0
    assert bright_gain < 1.05


def test_negative_shadows_darken_dark_areas(lighting):
    img = two_tone()
    dark_gain, bright_gain = middles(run(lighting, img, shadows=-100), img)
    assert dark_gain < 0.35 and bright_gain > 0.95


def test_negative_highlights_pull_down_bright_areas_only(lighting):
    img = two_tone()
    dark_gain, bright_gain = middles(run(lighting, img, highlights=-100), img)
    assert bright_gain < 0.6
    assert dark_gain == pytest.approx(1.0, abs=1e-3)


def test_local_texture_is_preserved(lighting):
    # The gain is smooth, so the relative texture within the dark half survives.
    img = two_tone()
    out = run(lighting, img, shadows=100)
    region_in, region_out = img[50:150, 20:60, 1], out[50:150, 20:60, 1]
    cv_in = region_in.std() / region_in.mean()
    cv_out = region_out.std() / region_out.mean()
    assert cv_out == pytest.approx(cv_in, rel=0.1)


def test_proxy_and_full_res_agree(lighting):
    # Resolution independence: a 2x downsampled input gives a 2x downsampled result.
    full = two_tone(size=400)
    small = full.reshape(200, 2, 200, 2, 3).mean(axis=(1, 3))
    out_full = evaluate(lighting, [full], {"shadows": 80, "highlights": -60}, scale=1.0)
    out_small = evaluate(lighting, [small], {"shadows": 80, "highlights": -60}, scale=0.5)
    down = out_full.reshape(200, 2, 200, 2, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(out_small[20:-20, 20:-20], down[20:-20, 20:-20], rtol=0.05)
