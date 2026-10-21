import numpy as np
import pytest

from imgfx import color

# sRGB -> ProPhoto as used inside LibRaw (dcraw's prophoto_rgb table).
LIBRAW_SRGB_TO_PROPHOTO = np.array(
    [[0.529317, 0.330092, 0.140588],
     [0.098368, 0.873465, 0.028169],
     [0.016879, 0.117663, 0.865457]]
)


def test_srgb_curve_key_points():
    x = np.array([0.0, 0.04045, 0.5, 1.0], np.float32)
    lin = color.srgb_to_linear(x)
    np.testing.assert_allclose(lin, [0.0, 0.04045 / 12.92, 0.21404114, 1.0], rtol=1e-5, atol=1e-7)


def test_srgb_round_trip_including_out_of_range():
    x = np.linspace(-0.2, 3.0, 2001, dtype=np.float32)
    np.testing.assert_allclose(color.srgb_to_linear(color.linear_to_srgb(x)), x, rtol=1e-5, atol=1e-6)
    assert np.all(np.isfinite(color.srgb_to_linear(x)))


def test_in_place_conversion_on_large_array_uses_strips():
    x = np.random.default_rng(0).random((1000, 7, 3), dtype=np.float32)
    expected = color.srgb_to_linear(x.copy())
    color.srgb_to_linear(x, out=x)
    np.testing.assert_array_equal(x, expected)


def test_srgb_to_prophoto_matches_libraw():
    np.testing.assert_allclose(color.SRGB_TO_PROPHOTO, LIBRAW_SRGB_TO_PROPHOTO, atol=1e-4)


def test_white_maps_to_white_both_ways():
    white = np.ones(3, np.float32)
    np.testing.assert_allclose(color.SRGB_TO_PROPHOTO @ white, white, atol=1e-6)
    np.testing.assert_allclose(color.PROPHOTO_TO_SRGB @ white, white, atol=1e-6)


def test_matrices_are_inverses():
    np.testing.assert_allclose(color.PROPHOTO_TO_SRGB @ color.SRGB_TO_PROPHOTO, np.eye(3), atol=1e-6)


def test_saturated_prophoto_green_is_outside_srgb():
    srgb = color.PROPHOTO_TO_SRGB @ np.array([0.0, 1.0, 0.0], np.float32)
    assert srgb[0] < 0 and srgb[2] < 0


def test_apply_matrix_in_place_on_rgba_view():
    rng = np.random.default_rng(3)
    img = rng.random((600, 5, 4), dtype=np.float32)
    expected = img[..., :3] @ color.SRGB_TO_PROPHOTO.T
    alpha = img[..., 3].copy()
    color.apply_matrix(img[..., :3], color.SRGB_TO_PROPHOTO, out=img[..., :3])
    np.testing.assert_allclose(img[..., :3], expected, rtol=1e-6)
    np.testing.assert_array_equal(img[..., 3], alpha)


def test_luminance_weights():
    np.testing.assert_allclose(color.LUMINANCE_WEIGHTS, [0.288040, 0.711874, 0.000086], atol=2e-4)
    assert abs(float(color.LUMINANCE_WEIGHTS.sum()) - 1.0) < 1e-6
    img = np.full((2, 2, 4), 0.5, np.float32)
    np.testing.assert_allclose(color.luminance(img), 0.5, rtol=1e-6)


def test_oklab_white_and_black():
    lab = color.prophoto_to_oklab(np.array([[1, 1, 1], [0, 0, 0]], np.float32))
    np.testing.assert_allclose(lab, [[1, 0, 0], [0, 0, 0]], atol=1e-6)


def test_oklab_matches_reference_values_for_srgb_primaries():
    # Reference OKLab of linear sRGB red and blue (Ottosson's published values).
    srgb = np.array([[1, 0, 0], [0, 0, 1]], np.float32)
    lab = color.prophoto_to_oklab(srgb @ color.SRGB_TO_PROPHOTO.T)
    np.testing.assert_allclose(lab[0], [0.62796, 0.22486, 0.12585], atol=2e-3)
    np.testing.assert_allclose(lab[1], [0.45201, -0.03246, -0.31153], atol=2e-3)


def test_oklab_round_trip_including_out_of_gamut():
    rng = np.random.default_rng(4)
    rgb = rng.uniform(-0.2, 2.0, (500, 3)).astype(np.float32)
    np.testing.assert_allclose(color.oklab_to_prophoto(color.prophoto_to_oklab(rgb)), rgb, atol=2e-5)


def test_oklab_neutral_lightness_is_cube_root_of_luminance():
    grey = np.full((1, 3), 0.18, np.float32)
    lab = color.prophoto_to_oklab(grey)
    assert lab[0, 0] == pytest.approx(0.18 ** (1 / 3), abs=1e-5)
    assert abs(lab[0, 1]) < 1e-6 and abs(lab[0, 2]) < 1e-6
