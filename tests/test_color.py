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


def test_working_to_prophoto_matches_libraw():
    np.testing.assert_allclose(color.WORKING_TO_PROPHOTO, LIBRAW_SRGB_TO_PROPHOTO, atol=1e-4)


def test_white_maps_to_white_both_ways():
    white = np.ones(3, np.float32)
    np.testing.assert_allclose(color.WORKING_TO_PROPHOTO @ white, white, atol=1e-6)
    np.testing.assert_allclose(color.PROPHOTO_TO_WORKING @ white, white, atol=1e-6)


def test_matrices_are_inverses():
    np.testing.assert_allclose(color.PROPHOTO_TO_WORKING @ color.WORKING_TO_PROPHOTO, np.eye(3), atol=1e-6)


def test_saturated_prophoto_green_is_outside_the_working_gamut():
    rgb = color.PROPHOTO_TO_WORKING @ np.array([0.0, 1.0, 0.0], np.float32)
    assert rgb[0] < 0 and rgb[2] < 0


def test_apply_matrix_in_place_on_rgba_view():
    rng = np.random.default_rng(3)
    img = rng.random((600, 5, 4), dtype=np.float32)
    expected = img[..., :3] @ color.WORKING_TO_PROPHOTO.T
    alpha = img[..., 3].copy()
    color.apply_matrix(img[..., :3], color.WORKING_TO_PROPHOTO, out=img[..., :3])
    np.testing.assert_allclose(img[..., :3], expected, rtol=1e-6)
    np.testing.assert_array_equal(img[..., 3], alpha)


def test_luminance_weights():
    np.testing.assert_allclose(color.LUMINANCE_WEIGHTS, [0.2126, 0.7152, 0.0722], atol=2e-4)
    assert abs(float(color.LUMINANCE_WEIGHTS.sum()) - 1.0) < 1e-6
    img = np.full((2, 2, 4), 0.5, np.float32)
    np.testing.assert_allclose(color.luminance(img), 0.5, rtol=1e-6)


def test_oklab_white_and_black():
    lab = color.rgb_to_oklab(np.array([[1, 1, 1], [0, 0, 0]], np.float32))
    np.testing.assert_allclose(lab, [[1, 0, 0], [0, 0, 0]], atol=1e-6)


def test_oklab_matches_reference_values_for_srgb_primaries():
    # Reference OKLab of linear sRGB red and blue (Ottosson's published values).
    lab = color.rgb_to_oklab(np.array([[1, 0, 0], [0, 0, 1]], np.float32))
    np.testing.assert_allclose(lab[0], [0.62796, 0.22486, 0.12585], atol=2e-4)
    np.testing.assert_allclose(lab[1], [0.45201, -0.03246, -0.31153], atol=2e-4)


def test_oklab_round_trip_including_out_of_gamut():
    rng = np.random.default_rng(4)
    rgb = rng.uniform(-0.2, 2.0, (500, 3)).astype(np.float32)
    np.testing.assert_allclose(color.oklab_to_rgb(color.rgb_to_oklab(rgb)), rgb, atol=2e-5)


def test_oklab_neutral_lightness_is_cube_root_of_luminance():
    grey = np.full((1, 3), 0.18, np.float32)
    lab = color.rgb_to_oklab(grey)
    assert lab[0, 0] == pytest.approx(0.18 ** (1 / 3), abs=1e-5)
    assert abs(lab[0, 1]) < 1e-6 and abs(lab[0, 2]) < 1e-6


# --- gamut compression ---------------------------------------------------------

def _prophoto_cube_surface(n=65):
    g = np.linspace(0, 1, n, dtype=np.float32)
    a, b = np.meshgrid(g, g)
    faces = []
    for fixed in range(3):
        for v in (0.0, 1.0):
            p = np.empty((n, n, 3), np.float32)
            p[..., fixed] = v
            others = [i for i in range(3) if i != fixed]
            p[..., others[0]], p[..., others[1]] = a, b
            faces.append(p.reshape(-1, 3))
    return np.concatenate(faces)


def test_compress_gamut_leaves_colours_inside_the_threshold_alone():
    rgb = np.random.default_rng(5).uniform(0.25, 1.0, (1000, 3)).astype(np.float32)
    np.testing.assert_array_equal(color.compress_gamut(rgb), rgb)


def test_compress_gamut_brings_every_prophoto_colour_inside():
    rgb = _prophoto_cube_surface() @ color.PROPHOTO_TO_WORKING.T
    assert rgb.min() < -0.5
    out = color.compress_gamut(rgb)
    assert out.min() >= -1e-5
    # The largest channel (the achromatic axis) is kept.
    np.testing.assert_allclose(out.max(axis=1), rgb.max(axis=1), rtol=1e-6)


def test_compress_gamut_maps_the_limit_onto_the_edge():
    lim = color.PROPHOTO_GAMUT_LIMIT[0]
    out = color.compress_gamut(np.array([[1 - lim, 1.0, 1.0]], np.float32))
    assert out[0, 0] == pytest.approx(0.0, abs=1e-5)


def test_compress_gamut_is_monotone_and_scale_invariant():
    # From grey towards ProPhoto green, which lies far outside sRGB.
    t = np.linspace(0, 1, 2001, dtype=np.float32)[:, None]
    grey = np.full(3, 0.5, np.float32)
    green = color.PROPHOTO_TO_WORKING @ np.array([0, 1, 0], np.float32)
    rgb = grey + t * (green - grey)
    out = color.compress_gamut(rgb)
    assert np.all(np.diff(out[:, 0]) <= 1e-6) and np.all(np.diff(out[:, 2]) <= 1e-6)
    np.testing.assert_allclose(color.compress_gamut(rgb * 4), out * 4, rtol=1e-5, atol=1e-6)


def test_compress_gamut_in_place_and_black():
    rgb = np.array([[0, 0, 0], [-0.2, 1.0, 0.5]], np.float32)
    expected = color.compress_gamut(rgb.copy())
    color.compress_gamut(rgb, out=rgb)
    np.testing.assert_array_equal(rgb, expected)
    np.testing.assert_array_equal(rgb[0], 0)


# --- Okhsv saturation ---------------------------------------------------------------

def _sat(rgb, srgb=False):
    rgb = np.array(rgb, np.float32)
    if srgb:
        rgb = color.srgb_to_linear(rgb / 255)
    return color.okhsv_saturation(color.rgb_to_oklab(rgb))


@pytest.mark.parametrize("rgb", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1),
                                 (0.1, 0, 0), (0, 0, 0.2), (0.5, 0.2, 0)])
def test_okhsv_saturation_is_1_on_the_gamut_edge_below_the_cusp(rgb):
    # A channel at 0 puts a colour on the edge between black and its hue's purest colour,
    # however dark. Ottosson draws that edge as a straight line, so allow a little.
    assert _sat(rgb) == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("rgb, most", [((255, 250, 240), 0.08), ((245, 248, 255), 0.08), ((255, 235, 215), 0.2),
                                       ((255, 200, 200), 0.3), ((20, 16, 14), 0.25)])
def test_okhsv_saturation_of_tints_near_white_and_black_is_low(rgb, most):
    # Okhsl, tried first, counted the first four as fully saturated.
    assert _sat(rgb, srgb=True) < most


@pytest.mark.parametrize("v", [0.0, 1e-4, 0.02, 0.5, 1.0, 3.0])
def test_okhsv_saturation_of_greys_is_0(v):
    assert _sat((v, v, v)) == 0


def test_okhsv_saturation_rises_from_grey_to_the_edge():
    t = np.linspace(0, 1, 21, dtype=np.float32)[:, None]
    mix = (1 - t) * np.array([0.3, 0.3, 0.3], np.float32) + t * np.array([0.6, 0.0, 0.0], np.float32)
    s = color.okhsv_saturation(color.rgb_to_oklab(mix))
    assert s[0] == 0 and s[-1] == pytest.approx(1, abs=0.02)
    assert np.all(np.diff(s) > 0)


def test_okhsv_saturation_of_colours_beyond_the_gamut():
    assert _sat((1.5, -0.1, 0.0)) == 1                          # negative channel: past the edge
    assert _sat((3.0, 2.9, 2.8)) == pytest.approx(_sat((1.0, 2.9 / 3, 2.8 / 3)), abs=1e-3)  # past white
    assert _sat((3.0, 2.9, 2.8)) < 0.1


def test_okhsv_saturation_of_pure_blue_is_1_at_every_brightness():
    # Pure blue's hue is where two of Ottosson's cases meet; float noise used to send
    # some brightnesses into the wrong one (0.92).
    ramp = np.zeros((200, 3), np.float32)
    ramp[:, 2] = np.linspace(0.001, 1, 200)
    assert color.okhsv_saturation(color.rgb_to_oklab(ramp)).min() > 0.999
