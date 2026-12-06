import itertools

import numpy as np
import pytest
from scipy.ndimage import uniform_filter1d

from imgfx import algorithms, color, io
from imgfx.pipeline import AlgorithmError, evaluate


@pytest.fixture(scope="module")
def light():
    alg = algorithms.load_file(algorithms.default_algorithms_dir() / "light.py")
    assert isinstance(alg, algorithms.Algorithm), getattr(alg, "message", alg)
    return alg


@pytest.fixture(scope="module")
def chart():
    img, _ = io.load_image("samples/6291c.jpg")
    return img


def run(alg, img, **values):
    return evaluate(alg, [img], values, scale=1.0)


def lightness(rgb):
    return color.rgb_to_oklab(rgb[..., :3])[..., 0]


def grey_ramp(n=400, top=1.0):
    """Neutral greys with OKLab lightness 0..top, one per column."""
    levels = np.linspace(0, top, n, dtype=np.float32) ** 3
    return np.repeat(levels[None, :, None], 3, axis=2).repeat(4, axis=0)


SETTINGS = [
    {}, {"shadows": 100}, {"shadows": -100}, {"highlights": 100}, {"highlights": -100},
    {"contrast": 100}, {"contrast": -100}, {"whites": 100}, {"whites": -100},
    {"blacks": 100}, {"blacks": -100}, {"shadows": 100, "highlights": -100},
    {"shadows": -100, "highlights": 100}, {"exposure": 2.0}, {"exposure": -2.0},
]


# --- the chart: smooth ramps, exact hue, in gamut --------------------------------

RAMP_ROWS = (140, 160, 180, 220, 238, 256, 300, 318, 336)


@pytest.mark.parametrize("tone_curve", ["none", "adobe raw"])
@pytest.mark.parametrize("values", SETTINGS)
def test_chart_ramps_stay_smooth_and_keep_hue(light, chart, tone_curve, values):
    out = run(light, chart, tone_curve=tone_curve, **values)
    srgb = out
    # Inside sRGB, up to the small tolerance Light allows below 0 for OKLab's bulge along
    # the blue edge (1.5 % of luminance; the display clips that sliver).
    assert srgb.min() > -0.016 and srgb.max() < 1.001, "every colour stays inside sRGB"
    for y in RAMP_ROWS:
        lab_in = color.rgb_to_oklab(chart[y, 10:1430])
        lab = color.rgb_to_oklab(out[y, 10:1430])
        # Lightness along the ramp never goes backwards (beyond the JPEG's own wiggle).
        assert np.diff(uniform_filter1d(lab[:, 0], 25)).min() > -1e-3
        # Hue is untouched wherever colour remains.
        c_in, c_out = np.hypot(*lab_in[:, 1:].T), np.hypot(*lab[:, 1:].T)
        # (Near-black colours, which Blacks crushes, are left out: their hue is float noise.)
        keep = (c_in > 0.04) & (c_out > 0.02) & (lab[:, 0] > 0.1)
        h_in, h_out = np.arctan2(lab_in[keep, 2], lab_in[keep, 1]), np.arctan2(lab[keep, 2], lab[keep, 1])
        assert np.degrees(np.abs((h_out - h_in + np.pi) % (2 * np.pi) - np.pi)).max() < 0.5


def test_no_crease_where_a_ramp_meets_the_gamut_edge(light, chart):
    # Shadows +100 lifts the dark saturated half of each ramp into the gamut edge; the
    # soft compression keeps the change in chroma along the ramp smooth (no kink).
    out = run(light, chart, shadows=100, tone_curve="none")
    for y in (160, 238, 318):
        lab = color.rgb_to_oklab(out[y, 10:1430])
        c = uniform_filter1d(np.hypot(lab[:, 1], lab[:, 2]), 15)
        assert np.abs(np.diff(c, 2)).max() < 4e-3



@pytest.mark.parametrize("values", [
    {"contrast": 100}, {"contrast": -100}, {"whites": 100}, {"whites": -100},
    {"blacks": 100}, {"blacks": -100},
])
def test_curves_leave_no_crease_in_colour_ramps(light, chart, values):
    # Whites used to scale chroma by its slope, which drops to 0 where it clips: bright
    # saturated colours went pale in a step just short of white.
    out = run(light, chart, tone_curve="none", **values)
    for y in (160, 238, 318):
        lab = color.rgb_to_oklab(out[y, 10:1430])
        c = uniform_filter1d(np.hypot(lab[:, 1], lab[:, 2]), 15)
        L = uniform_filter1d(lab[:, 0], 15)
        assert np.abs(np.diff(c, 2)).max() < 4e-3
        assert np.abs(np.diff(L, 2)).max() < 4e-3

# --- tone response on greys --------------------------------------------------------

@pytest.mark.parametrize("tone_curve", ["none", "adobe raw"])
@pytest.mark.parametrize("values", SETTINGS)
def test_grey_response_is_monotone_and_bounded(light, tone_curve, values):
    out = run(light, grey_ramp(top=1.2), tone_curve=tone_curve, **values)
    assert out.min() >= -1e-6 and out.max() <= 1  # -1e-6: rounding at black
    L = lightness(out[0])
    assert np.all(np.diff(L) >= -1e-5)
    assert np.abs(out[0, :, 0] - out[0, :, 2]).max() < 1e-4, "greys stay grey"


def test_slider_combinations_never_reverse_tones(light):
    g = light.run.__globals__
    x = np.linspace(0, 1.3, 1301, dtype=np.float32)
    for s, h in itertools.product(range(-100, 101, 25), repeat=2):
        y = x + g["_local_shift"](x, s, h)
        assert (np.diff(y) / np.diff(x)).min() >= g["MIN_SLOPE"] - 1e-3, (s, h)


def test_tone_curve_none_is_identity_at_defaults(light, chart):
    out = run(light, chart, tone_curve="none")
    # Only the soft gamut compression touches anything: the most saturated colours.
    lab_in, lab = color.rgb_to_oklab(chart), color.rgb_to_oklab(out)
    np.testing.assert_allclose(lab[..., 0], lab_in[..., 0], atol=1e-4)
    c_in, c_out = np.hypot(lab_in[..., 1], lab_in[..., 2]), np.hypot(lab[..., 1], lab[..., 2])
    assert (c_out / np.maximum(c_in, 1e-6))[c_in > 0.02].min() > 0.96


def test_adobe_raw_tone_curve_follows_acr3_for_greys(light):
    from imgfx.acr3 import acr3, exposure_ramp

    img = grey_ramp()
    y_in = img[0, :, 1]
    np.testing.assert_allclose(run(light, img)[0, :, 1], acr3(exposure_ramp(y_in)), atol=2e-3)


def test_exposure_multiplies_before_everything(light):
    img = grey_ramp(top=0.7)
    np.testing.assert_allclose(run(light, img, exposure=1.0), run(light, img * 2), atol=1e-5)


# --- which tones Shadows and Highlights reach ------------------------------------------

def tone(rgb):
    """Toe-corrected lightness Lr, the scale Light's sliders work on."""
    return color.toe(lightness(rgb))


def grey(Lr, shape=(4, 4)):
    """A uniform grey patch of toe-corrected lightness Lr."""
    return np.full((*shape, 3), color.toe_inv(np.float32(Lr)) ** 3, np.float32)


def shift_on(light, Lr, **values):
    """Change in toe-corrected lightness of a uniform grey patch of lightness Lr."""
    return float(tone(run(light, grey(Lr), tone_curve="none", **values))[2, 2] - Lr)


def test_shadows_and_highlights_mirror_each_other(light):
    # Mirror images from the middle out to each mask's peak; beyond its peak, pulling
    # highlights down deliberately stays at full strength (to recover values past white).
    for L in (0.3, 0.35, 0.4, 0.45, 0.5):
        assert shift_on(light, L, shadows=100) == pytest.approx(-shift_on(light, 1 - L, highlights=-100), abs=2e-3)


def test_shadows_hold_black_and_highlights_hold_white(light):
    assert shift_on(light, 0.3, shadows=100) > 0.2
    assert shift_on(light, 0.02, shadows=100) < 0.02
    assert shift_on(light, 0.0, shadows=100) == pytest.approx(0, abs=1e-4)
    assert shift_on(light, 0.7, highlights=100) > 0.1
    assert shift_on(light, 1.0, highlights=100) == pytest.approx(0, abs=1e-4)
    assert shift_on(light, 0.95, shadows=100) == pytest.approx(0, abs=2e-3)
    assert shift_on(light, 0.1, highlights=-100) == pytest.approx(0, abs=2e-3)


def test_negative_settings_undo_positive_ones(light):
    g = light.run.__globals__
    x = np.linspace(0, 1, 501, dtype=np.float32)
    for name in ("shadows", "highlights"):
        up = {"shadows": (100, 0), "highlights": (0, 100)}[name]
        down = {"shadows": (-100, 0), "highlights": (0, -100)}[name]
        lifted = x + g["_local_shift"](x, *up)
        if name == "highlights":
            continue  # pulling highlights down also recovers values past white, so it is not the inverse of pushing
        back = lifted + g["_local_shift"](lifted, *down)
        np.testing.assert_allclose(back, x, atol=2e-3)


def test_saturated_blue_is_not_treated_as_a_deep_shadow(light):
    # Pure blue has luminance 0.06 but OKLab lightness 0.45: a mid-tone, not a shadow.
    blue = np.zeros((4, 4, 3), np.float32)
    blue[...] = (0, 0, 1)
    dark = np.full((4, 4, 3), 0.06, np.float32)  # a grey with the same luminance
    lift_blue = lightness(run(light, blue, tone_curve="none", shadows=100))[2, 2] - lightness(blue)[2, 2]
    lift_dark = lightness(run(light, dark, tone_curve="none", shadows=100))[2, 2] - lightness(dark)[2, 2]
    assert lift_blue < lift_dark


# --- local behaviour, alpha, scale ---------------------------------------------------

def two_tone(dark=0.02, bright=0.7, size=200):
    rng = np.random.default_rng(0)
    img = np.empty((size, size, 3), np.float32)
    img[:, : size // 2] = dark
    img[:, size // 2 :] = bright
    img *= 1 + 0.05 * rng.standard_normal((size, size, 1)).astype(np.float32)
    return img


def test_local_texture_keeps_its_lightness_contrast(light):
    img = two_tone()
    L_in = lightness(img)[50:150, 20:80]
    L_out = lightness(run(light, img, tone_curve="none", shadows=100))[50:150, 20:80]
    assert L_out.mean() > L_in.mean() + 0.1
    assert L_out.std() == pytest.approx(L_in.std(), rel=0.15)  # the shift is smooth, detail stays


def with_alpha(rgb, alpha):
    a = np.broadcast_to(np.float32(alpha), rgb.shape[:2])[..., None]
    return np.concatenate([rgb * a, a], axis=2)


def test_alpha_is_preserved_and_partial_transparency_does_not_matter(light):
    rgb = two_tone()
    opaque = run(light, with_alpha(rgb, 1.0), shadows=60, highlights=-40, contrast=20)
    faint = run(light, with_alpha(rgb, 0.3), shadows=60, highlights=-40, contrast=20)
    np.testing.assert_array_equal(faint[..., 3], np.float32(0.3))
    np.testing.assert_allclose(faint[..., :3] / np.float32(0.3), opaque[..., :3], rtol=1e-3, atol=1e-5)


def test_transparent_areas_do_not_affect_their_neighbours(light):
    rgb = np.full((200, 200, 3), 0.05, np.float32)
    alpha = np.zeros((200, 200), np.float32)
    alpha[:, :100] = 1
    out = run(light, with_alpha(rgb, alpha), shadows=100)
    row = out[100, :100, 0]
    assert row[95:].max() == pytest.approx(row[:20].mean(), rel=2e-3)


def test_proxy_and_full_res_agree(light):
    full = two_tone(size=400)
    small = full.reshape(200, 2, 200, 2, 3).mean(axis=(1, 3))
    values = {"shadows": 80, "highlights": -60, "contrast": 30}
    out_full = evaluate(light, [full], values, scale=1.0)
    out_small = evaluate(light, [small], values, scale=0.5)
    down = out_full.reshape(200, 2, 200, 2, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(out_small[20:-20, 20:-20], down[20:-20, 20:-20], rtol=0.05, atol=2e-3)


def test_a_vector_input_is_rejected(light):
    with pytest.raises(AlgorithmError, match="expects image, got vector"):
        run(light, np.ones((10, 10, 2), np.float32))


def test_a_scalar_input_is_adjusted_as_grey(light):
    out = run(light, np.full((10, 10), 0.5, np.float32))
    assert out.shape == (10, 10, 3)
    np.testing.assert_allclose(out[..., 0], out[..., 2], atol=1e-5)


def test_tone_curve_default_depends_on_the_kind_of_input(light):
    assert light.defaults("display")["tone_curve"] == "none"     # e.g. a JPEG: already rendered
    assert light.defaults("scene")["tone_curve"] == "adobe raw"  # raw camera data
    assert light.defaults()["tone_curve"] == "adobe raw"
    assert light.params["tone_curve"].options == ("adobe raw", "none")  # no hidden "auto"


# --- Exposure on saturated colours and greys (tone curve "none") ---------------------------

PATCH_XS = [60 + 120 * i for i in range(12)]  # the chart's 12 saturated patches, row 60
GREY_XS = PATCH_XS                             # the grey steps, row 540


@pytest.mark.parametrize("ev", [0.5, 1.0, 2.0])
def test_exposure_keeps_saturated_colours_coloured_and_alike(light, chart, ev):
    lab_in = color.rgb_to_oklab(chart[60, PATCH_XS])
    lab = color.rgb_to_oklab(run(light, chart, tone_curve="none", exposure=ev)[60, PATCH_XS])
    kept = np.hypot(lab[:, 1], lab[:, 2]) / np.hypot(lab_in[:, 1], lab_in[:, 2])
    assert kept.min() > 0.9, "no patch bleaches towards white"
    assert kept.max() - kept.min() < 0.05, "every hue responds alike"
    drift = np.degrees(np.abs((np.arctan2(lab[:, 2], lab[:, 1]) - np.arctan2(lab_in[:, 2], lab_in[:, 1]) + np.pi) % (2 * np.pi) - np.pi))
    assert drift.max() < 0.5


def test_exposure_rolls_greys_smoothly_into_white(light, chart):
    greys = chart[540, GREY_XS, 1]
    keep = greys > 0  # the last sample point falls on the black "100%" label
    order = np.argsort(greys[keep])
    g_in = greys[keep][order]
    out = run(light, chart, tone_curve="none", exposure=1.0)[540, GREY_XS, 1][keep][order]
    assert np.all(np.diff(out) > 0), "no flat stretch before white"
    assert out.max() <= 1.0 and out[-1] > 0.95
    dark = g_in < 0.15
    np.testing.assert_allclose(out[dark], 2 * g_in[dark], rtol=1e-3)  # below the shoulder: a plain x2


def test_shoulder_is_identity_without_positive_exposure(light):
    g = light.run.__globals__
    x = np.linspace(0, 1, 101, dtype=np.float32)
    np.testing.assert_array_equal(g["_shoulder"](x, 1.0), x)
    y = g["_shoulder"](np.linspace(0, 2 ** (1 / 3), 501, dtype=np.float32), 2 ** (1 / 3))
    assert np.all(np.diff(y) > 0) and y[-1] == pytest.approx(1.0, abs=1e-6)


# --- Contrast, Whites and Blacks: strong enough to see, smooth, reversible ---------------

@pytest.mark.parametrize("values", [
    {"contrast": 100}, {"contrast": -100}, {"whites": 100}, {"whites": -100},
    {"blacks": 100}, {"blacks": -100}, {"shadows": 100}, {"shadows": -100},
    {"highlights": 100}, {"highlights": -100},
])
def test_every_slider_at_full_strength_is_clearly_visible(light, values):
    # A grey ramp even on screen (sRGB): somewhere along it the slider moves a tone by at
    # least 30 of 255 levels (each did no more than a handful in the old Lighting).
    levels = np.linspace(0, 1, 256, dtype=np.float32)
    img = np.repeat(color.srgb_to_linear(levels)[None, :, None], 3, axis=2).repeat(4, axis=0)
    out = run(light, img, tone_curve="none", **values)
    shown = color.linear_to_srgb(np.clip(out[0, :, 0], 0, 1))
    assert np.abs(shown - levels).max() > 30 / 255


def test_whites_moves_the_white_point(light):
    wp = 1 - light.run.__globals__["WHITES_RANGE"]
    assert shift_on(light, wp, whites=100) + wp > 0.98           # reaches white
    assert shift_on(light, 1.0, whites=-100) + 1 == pytest.approx(wp, abs=2e-3)
    for w in (100, -100):
        assert shift_on(light, 0.0, whites=w) == pytest.approx(0, abs=1e-4)  # black stays
        assert abs(shift_on(light, 0.2, whites=w)) < 0.01                    # shadows barely move


def test_blacks_moves_the_black_point(light):
    bp = light.run.__globals__["BLACKS_RANGE"]
    assert shift_on(light, bp, blacks=-100) + bp < 0.02          # crushed to black
    assert shift_on(light, 0.0, blacks=100) == pytest.approx(bp, abs=2e-3)
    for b in (100, -100):
        assert shift_on(light, 1.0, blacks=b) == pytest.approx(0, abs=1e-4)  # white stays
        assert abs(shift_on(light, 0.8, blacks=b)) < 0.01                    # highlights barely move


def test_opposite_curve_settings_undo_each_other(light):
    g = light.run.__globals__
    x = np.linspace(0, 1, 501, dtype=np.float32)
    for v in (30, 100):
        np.testing.assert_allclose(g["_contrast"](g["_contrast"](x, v), -v), x, atol=1e-4)
        inside = x < 0.9  # whites + clips softly just below white
        np.testing.assert_allclose(g["_whites"](g["_whites"](x, -v), v)[inside], x[inside], atol=1e-3)
        inside = x > 0.1  # blacks - clips softly just above black
        np.testing.assert_allclose(g["_blacks"](g["_blacks"](x, v), -v)[inside], x[inside], atol=1e-3)


@pytest.mark.parametrize("values", [
    {"contrast": 70, "whites": 60, "blacks": -60}, {"contrast": -70, "whites": -60, "blacks": 60},
    {"whites": 100, "blacks": -100}, {"contrast": 100, "whites": -100, "blacks": 100},
])
def test_curves_are_smooth_and_monotone(light, values):
    g = light.run.__globals__
    y = g["_global_curve"](values.get("contrast", 0), values.get("whites", 0), values.get("blacks", 0))
    x = g["_GRID"]
    slope = np.diff(y) / np.diff(x)
    assert slope.min() >= -1e-4
    assert np.abs(np.diff(slope)).max() < 0.05, "no kinks"


def saturation(rgb):
    return color.okhsv_saturation(color.rgb_to_oklab(np.clip(rgb, 0, 1)))


def test_contrast_adds_colour_to_mid_tones_and_takes_it_away_when_negative(light):
    # Mid-tone colours (sRGB 180,60,50 / 60,120,180 / 90,140,70), as a per-channel S-curve
    # would: Lightroom's Contrast saturates too.
    cols = color.srgb_to_linear(np.array([[180, 60, 50], [60, 120, 180], [90, 140, 70]], np.float32) / 255)
    img = cols[None].repeat(2, axis=0)
    s0 = saturation(img)[0]
    more = saturation(run(light, img, tone_curve="none", contrast=60))[0]
    less = saturation(run(light, img, tone_curve="none", contrast=-60))[0]
    assert np.all(more > s0 + 0.05) and np.all(less < s0 - 0.05)


def test_whites_keeps_bright_saturated_colours_saturated(light, chart):
    # Up to the green primary, the green ramp keeps its chroma under Whites +100 (it was
    # scaled by the curve's slope, which drops to 0 where Whites clips: pale in a step).
    row = chart[238, 10:1430]
    lab_in = color.rgb_to_oklab(row)
    lab = color.rgb_to_oklab(run(light, chart, tone_curve="none", whites=100)[238, 10:1430])
    upto = (lab_in[:, 0] > 0.4) & (lab_in[:, 0] < 0.86) & (np.arange(len(row)) < 800)
    kept = np.hypot(lab[upto, 1], lab[upto, 2]) / np.hypot(lab_in[upto, 1], lab_in[upto, 2])
    assert kept.min() > 0.85
