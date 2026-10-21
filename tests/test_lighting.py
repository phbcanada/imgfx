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


def with_alpha(rgb, alpha):
    a = np.broadcast_to(np.float32(alpha), rgb.shape[:2])[..., None]
    return np.concatenate([rgb * a, a], axis=2)


def test_alpha_is_preserved(lighting):
    alpha = np.linspace(0, 1, 200, dtype=np.float32)[None, :].repeat(200, 0)
    img = with_alpha(two_tone(), alpha)
    out = run(lighting, img, exposure=0.5, shadows=50, highlights=-30)
    assert out.shape == (200, 200, 4)
    np.testing.assert_array_equal(out[..., 3], img[..., 3])


def test_partial_transparency_does_not_change_the_adjustment(lighting):
    # Same colours at alpha 1 and alpha 0.3: identical straight (unpremultiplied) result.
    rgb = two_tone()
    opaque = run(lighting, with_alpha(rgb, 1.0), shadows=100, highlights=-100)
    faint = run(lighting, with_alpha(rgb, 0.3), shadows=100, highlights=-100)
    np.testing.assert_allclose(faint[..., :3] / 0.3, opaque[..., :3], rtol=1e-4)


def test_transparent_areas_do_not_darken_their_neighbours(lighting):
    # Opaque mid-tone on the left, fully transparent on the right. Without
    # alpha weighting, the "black" transparent half would read as deep shadow
    # and give the opaque pixels near the boundary an extra lift.
    rgb = np.full((200, 200, 3), 0.1, np.float32)
    alpha = np.zeros((200, 200), np.float32)
    alpha[:, :100] = 1
    out = run(lighting, with_alpha(rgb, alpha), shadows=100)
    gain = out[100, :100, 0] / 0.1
    assert gain[95:].max() == pytest.approx(gain[:20].mean(), rel=1e-3)


def grey_ramp(stops_lo=-10, stops_hi=4, n=500):
    """Grey levels from 2**stops_lo to 2**stops_hi times mid grey, one per column."""
    levels = 0.18 * np.exp2(np.linspace(stops_lo, stops_hi, n, dtype=np.float32))
    return np.repeat(levels[None, :, None], 3, axis=2).repeat(4, axis=0)


@pytest.mark.parametrize("contrast", [100, -100])
def test_contrast_keeps_mid_grey_and_tone_order(lighting, contrast):
    img = grey_ramp()
    out = run(lighting, img, contrast=contrast)[0, :, 1]
    assert np.all(np.diff(out) > 0), "tone curve must never reverse"
    mid = np.full((4, 4, 3), 0.18, np.float32)
    np.testing.assert_allclose(run(lighting, mid, contrast=contrast), mid, rtol=1e-5)


def test_positive_contrast_spreads_tones_around_mid_grey(lighting):
    img = grey_ramp()
    stops_in = np.log2(img[0, :, 1] / 0.18)
    stops_out = np.log2(run(lighting, img, contrast=100)[0, :, 1] / 0.18)
    push = stops_out - stops_in
    two_up, two_down = np.argmin(abs(stops_in - 2)), np.argmin(abs(stops_in + 2))
    assert push[two_up] > 0.5 and push[two_down] < -0.5
    # Far from mid grey the push fades: deep blacks are not crushed further.
    assert abs(push[0]) < abs(push[two_down])


def test_negative_contrast_pulls_tones_toward_mid_grey(lighting):
    img = grey_ramp()
    stops_in = np.log2(img[0, :, 1] / 0.18)
    stops_out = np.log2(run(lighting, img, contrast=-100)[0, :, 1] / 0.18)
    two_up = np.argmin(abs(stops_in - 2))
    assert 0 < stops_out[two_up] < stops_in[two_up]


def test_contrast_ignores_partial_transparency(lighting):
    rgb = two_tone()
    opaque = run(lighting, with_alpha(rgb, 1.0), contrast=70)
    faint = run(lighting, with_alpha(rgb, 0.4), contrast=70)
    np.testing.assert_allclose(faint[..., :3] / 0.4, opaque[..., :3], rtol=1e-4)
    np.testing.assert_array_equal(faint[..., 3], np.float32(0.4))


def test_scalar_input_is_rejected(lighting):
    from imgfx.pipeline import AlgorithmError

    with pytest.raises(AlgorithmError, match="rgb or rgba"):
        run(lighting, np.ones((10, 10), np.float32), shadows=10)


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
