import numpy as np
import pytest

from imgfx import algorithms
from imgfx.pipeline import AlgorithmError, evaluate


@pytest.fixture(scope="module")
def lighting():
    alg = algorithms.load_file(algorithms.default_algorithms_dir() / "lighting.py")
    assert isinstance(alg, algorithms.Algorithm), getattr(alg, "message", alg)
    return alg


def run(alg, img, **values):
    return evaluate(alg, [img], values, scale=1.0)


def grey_ramp(stops_lo=-12.0, stops_hi=6.0, n=600):
    """Neutral greys from 2**stops_lo to 2**stops_hi times mid grey, one per column."""
    levels = 0.18 * np.exp2(np.linspace(stops_lo, stops_hi, n, dtype=np.float32))
    return np.repeat(levels[None, :, None], 3, axis=2).repeat(4, axis=0)


def curve(alg, **values):
    """(input levels, output levels) of the global tone response on a grey ramp."""
    img = grey_ramp()
    return img[0, :, 1], run(alg, img, **values)[0, :, 1]


def at(levels_in, levels_out, level):
    return float(np.interp(level, levels_in, levels_out))


def two_tone(dark=0.02, bright=0.7, size=200):
    """Left half dark, right half bright, with a little texture."""
    rng = np.random.default_rng(0)
    img = np.empty((size, size, 3), np.float32)
    img[:, : size // 2] = dark
    img[:, size // 2 :] = bright
    img *= 1 + 0.05 * rng.standard_normal((size, size, 1)).astype(np.float32)
    return img


def with_alpha(rgb, alpha):
    a = np.broadcast_to(np.float32(alpha), rgb.shape[:2])[..., None]
    return np.concatenate([rgb * a, a], axis=2)


# --- tone map ------------------------------------------------------------------

SLIDER_EXTREMES = [
    {},
    {"contrast": 100}, {"contrast": -100},
    {"whites": 100}, {"whites": -100},
    {"blacks": 100}, {"blacks": -100},
    {"contrast": 60, "whites": -40, "blacks": -50},
]


@pytest.mark.parametrize("tone_map", ["adobe", "scene", "display"])
@pytest.mark.parametrize("values", SLIDER_EXTREMES)
def test_tone_map_is_monotone_and_bounded(lighting, tone_map, values):
    _, out = curve(lighting, tone_map=tone_map, **values)
    assert out.min() >= 0 and out.max() <= 1
    assert np.all(np.diff(out) >= -1e-6), "tone curve must never reverse"


def test_scene_defaults_keep_grey_near_grey_and_roll_off_highlights(lighting):
    x, y = curve(lighting, tone_map="scene")
    assert at(x, y, 0.18) == pytest.approx(0.18, rel=0.06)
    assert run(lighting, np.zeros((2, 2, 3), np.float32), tone_map="scene").max() == 0  # black stays black
    # The shoulder: sensor white (1.0) lands below display white; the curve flattens
    # towards the white point (~1.2 scene) and holds there.
    assert 0.8 < at(x, y, 1.0) < 0.95
    slope = lambda a, b: (at(x, y, b) - at(x, y, a)) / (b - a)  # noqa: E731
    assert slope(0.6, 0.8) < slope(0.1, 0.2)
    assert at(x, y, 1.25) == at(x, y, 4.0) == 1.0


def test_display_defaults_are_identity_below_the_shoulder(lighting):
    rng = np.random.default_rng(1)
    img = (rng.random((20, 20, 3)) * 0.9).astype(np.float32)
    np.testing.assert_allclose(run(lighting, img, tone_map="display"), img, rtol=2e-3, atol=1e-4)


def test_exposure_is_a_multiply_before_the_tone_map(lighting):
    img = grey_ramp()
    np.testing.assert_allclose(run(lighting, img, exposure=1.0), run(lighting, img * 2), rtol=1e-5)


@pytest.mark.parametrize("tone_map", ["adobe", "scene", "display"])
def test_contrast_spreads_tones_around_grey(lighting, tone_map):
    x, base = curve(lighting, tone_map=tone_map)
    _, more = curve(lighting, tone_map=tone_map, contrast=100)
    _, less = curve(lighting, tone_map=tone_map, contrast=-100)
    dark, light = 0.18 / 4, 0.18 * 2
    assert at(x, more, dark) < at(x, base, dark) < at(x, less, dark)
    assert at(x, more, light) > at(x, base, light) > at(x, less, light)


def test_whites_move_the_white_point(lighting):
    x, base = curve(lighting, tone_map="scene")
    _, up = curve(lighting, tone_map="scene", whites=100)
    _, down = curve(lighting, tone_map="scene", whites=-100)
    assert at(x, up, 1.0) == pytest.approx(1.0, abs=1e-3)  # sensor white reaches display white
    assert at(x, down, 1.0) < at(x, base, 1.0) - 0.1
    # The white point drives the curve: upper tones move far more than deep shadows.
    for curve_ in (up, down):
        assert abs(at(x, curve_, 0.36) - at(x, base, 0.36)) > 5 * abs(at(x, curve_, 0.18 / 8) - at(x, base, 0.18 / 8))
    assert at(x, down, 0.18 / 8) == pytest.approx(at(x, base, 0.18 / 8), rel=0.15)


def test_blacks_bend_the_toe(lighting):
    x, base = curve(lighting, tone_map="scene")
    _, crush = curve(lighting, tone_map="scene", blacks=-100)
    _, lift = curve(lighting, tone_map="scene", blacks=100)
    deep = 0.18 / 32
    assert at(x, crush, deep) < 0.5 * at(x, base, deep)
    assert at(x, lift, 0.18 / 1000) > 0.025
    # Crushing rescales the curve below white: grey drops a little, white doesn't.
    assert at(x, crush, 0.18) == pytest.approx(at(x, base, 0.18), rel=0.2)
    assert at(x, crush, 1.0) == pytest.approx(at(x, base, 1.0), rel=0.01)


def test_out_of_range_colour_desaturates_instead_of_clipping_per_channel(lighting):
    img = np.zeros((2, 2, 3), np.float32)
    img[...] = (40.0, 4.0, 0.5)  # very bright orange
    out = run(lighting, img, tone_map="scene")
    assert out.max() <= 1
    assert out[0, 0, 1] > 0.5, "the overflow goes towards white, not a pure clipped hue"


def test_adobe_defaults_follow_the_dng_reference_rendering(lighting):
    from imgfx.acr3 import acr3, exposure_ramp

    x, y = curve(lighting)  # adobe is the default
    expected = acr3(exposure_ramp(x))
    np.testing.assert_allclose(y, expected, atol=2e-3)
    assert at(x, y, 0.18) == pytest.approx(0.388, abs=0.01)  # ACR3 renders grey bright
    assert at(x, y, 0.002) == 0  # below the 0.5 % black clip (its toe starts at 0.25 %)
    assert at(x, y, 1.0) == pytest.approx(1.0, abs=1e-3)


def test_adobe_rgb_tone_keeps_hue_and_raises_saturation_in_the_shadows(lighting):
    # A dark blue-grey: the curve is steep there, so the channels spread apart.
    img = np.zeros((2, 2, 3), np.float32)
    img[...] = (0.02, 0.03, 0.05)
    out = run(lighting, img)[0, 0]
    # Hue: the middle channel keeps its relative position between the others.
    assert (out[1] - out[0]) / (out[2] - out[0]) == pytest.approx((0.03 - 0.02) / (0.05 - 0.02), rel=1e-3)
    # Saturation: blue/red ratio grows (a luminance-ratio tone map would keep it at 2.5).
    assert out[2] / out[0] > 2.5 * 1.3
    scene = run(lighting, img, tone_map="scene")[0, 0]
    assert scene[2] / scene[0] == pytest.approx(2.5, rel=1e-3)


# --- which tones each slider reaches -------------------------------------------------

def gain(alg, stops, tone_map="scene", **values):
    """Change in stops each setting makes to a uniform patch `stops` from grey."""
    img = np.full((8, 8, 3), 0.18 * 2.0 ** stops, np.float32)
    out = run(alg, img, tone_map=tone_map, **values)[4, 4, 1]
    ref = run(alg, img, tone_map=tone_map)[4, 4, 1]
    return float(np.log2(max(out, 1e-12) / max(ref, 1e-12)))


def reach(alg, tm, **values):
    """How far a setting moves uniform tones on screen.

    Returns (displayed tones at defaults, shift of each on the displayed scale) for
    uniform patches from 8 stops below grey to 3 above; clipped patches shift 0.
    """
    levels = 0.18 * np.exp2(np.linspace(-8, 3, 111))
    def out(**k):
        img = np.repeat(levels[None, :, None], 3, axis=2).astype(np.float32)
        return run(alg, img, tone_map=tm, **k)[0, :, 1]
    base = out()
    t = base ** (1 / 2.2)
    shift = out(**values) ** (1 / 2.2) - t
    shift[(base <= 1e-4) | (base >= 0.999)] = 0
    return t, shift


def half_span(t, shift):
    """Displayed tones where the shift is at least half its largest size."""
    big = t[np.abs(shift) >= np.abs(shift).max() / 2]
    return big.min(), big.max()


@pytest.mark.parametrize("tm", ["scene", "adobe"])
def test_shadows_lift_shadows_but_hold_the_black_point(lighting, tm):
    t, shift = reach(lighting, tm, shadows=100)
    assert shift.max() > 0.25 and shift.min() > -1e-6
    lo, hi = half_span(t, shift)
    assert lo < 0.25 and hi > 0.5  # broad, reaching past the middle
    assert np.abs(shift[t > 0.85]).max() < 0.02  # leaving the highlights alone
    # Near-black stays near black: deep tones move far less than the shadows proper.
    assert gain(lighting, -9, tm, shadows=100) < 0.25
    assert gain(lighting, -9, tm, shadows=-100) > -0.25


@pytest.mark.parametrize("tm", ["scene", "adobe"])
def test_highlights_reach_down_to_grey_and_respect_white(lighting, tm):
    t, shift = reach(lighting, tm, highlights=-100)
    assert shift.min() < -0.3 and shift.max() < 1e-6
    lo, hi = half_span(t, shift)
    assert lo < 0.55 and hi > 0.95  # broad, reaching below the middle
    assert np.abs(shift[t < 0.2]).max() < 0.02  # shadows untouched
    assert gain(lighting, 1, tm, highlights=100) > 0.3
    assert gain(lighting, 3, tm, highlights=100) == pytest.approx(0, abs=0.01)  # white held
    # Pulling down keeps working past white: blown areas come back below white.
    past_white = np.full((8, 8, 3), 0.18 * 2.0 ** 4, np.float32)
    assert run(lighting, past_white, tone_map=tm)[4, 4, 1] == 1.0
    assert run(lighting, past_white, tone_map=tm, highlights=-100)[4, 4, 1] < 0.95


def test_shadows_and_highlights_mirror_each_other_on_screen(lighting):
    t, up = reach(lighting, "adobe", shadows=100)
    _, down = reach(lighting, "adobe", highlights=-100)
    s_lo, s_hi = half_span(t, up)
    h_lo, h_hi = half_span(t, down)
    assert abs((s_hi - 0.5) - (0.5 - h_lo)) < 0.04  # equally far past the middle
    assert up.max() == pytest.approx(-down.min(), rel=0.15)  # equally strong


@pytest.mark.parametrize("tm", ["scene", "adobe"])
def test_contrast_reaches_both_quarter_tones(lighting, tm):
    # Measured on the display tone scale (gamma 2.2), where a bump in either half looks alike.
    x, base = curve(lighting, tone_map=tm)
    _, more = curve(lighting, tone_map=tm, contrast=100)
    tone = lambda c, level: at(x, c, level) ** (1 / 2.2)  # noqa: E731
    for level in (0.18 / 4, 0.18 * 2.5):
        assert abs(tone(more, level) - tone(base, level)) > 0.05


# --- local highlights / shadows ---------------------------------------------------

def middles(out, ref):
    """Gain against the reference render in the middle of each half, away from the edge."""
    ratio = out / ref
    return ratio[50:150, 20:60].mean(), ratio[50:150, 140:180].mean()


def test_shadows_lift_dark_areas_more_than_bright(lighting):
    img = two_tone()
    ref = run(lighting, img)
    dark_gain, bright_gain = middles(run(lighting, img, shadows=100), ref)
    assert dark_gain > 2.0
    assert bright_gain < 1.1


def test_negative_highlights_pull_down_bright_areas_only(lighting):
    img = two_tone()
    ref = run(lighting, img)
    dark_gain, bright_gain = middles(run(lighting, img, highlights=-100), ref)
    assert bright_gain < 0.8
    assert dark_gain > 0.85  # the wide mask barely touches the dark half


def test_local_texture_is_preserved(lighting):
    # The gain is smooth, so relative texture within the dark half survives a strong lift.
    img = two_tone()
    out = run(lighting, img, shadows=100, tone_map="display")
    ref = run(lighting, img, tone_map="display")
    cv = lambda a: a.std() / a.mean()  # noqa: E731
    assert cv(out[50:150, 20:60, 1]) == pytest.approx(cv(ref[50:150, 20:60, 1]), rel=0.15)


def test_proxy_and_full_res_agree(lighting):
    full = two_tone(size=400)
    small = full.reshape(200, 2, 200, 2, 3).mean(axis=(1, 3))
    values = {"shadows": 80, "highlights": -60, "contrast": 30}
    out_full = evaluate(lighting, [full], values, scale=1.0)
    out_small = evaluate(lighting, [small], values, scale=0.5)
    down = out_full.reshape(200, 2, 200, 2, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(out_small[20:-20, 20:-20], down[20:-20, 20:-20], rtol=0.05)


# --- alpha ------------------------------------------------------------------------

def test_alpha_is_preserved(lighting):
    alpha = np.linspace(0, 1, 200, dtype=np.float32)[None, :].repeat(200, 0)
    img = with_alpha(two_tone(), alpha)
    out = run(lighting, img, exposure=0.5, shadows=50, highlights=-30, contrast=20)
    assert out.shape == (200, 200, 4)
    np.testing.assert_array_equal(out[..., 3], img[..., 3])


@pytest.mark.parametrize("values", [{}, {"shadows": 100, "highlights": -100}, {"contrast": 70, "blacks": -40}])
def test_partial_transparency_does_not_change_the_adjustment(lighting, values):
    rgb = two_tone()
    opaque = run(lighting, with_alpha(rgb, 1.0), **values)
    faint = run(lighting, with_alpha(rgb, 0.3), **values)
    np.testing.assert_allclose(faint[..., :3] / np.float32(0.3), opaque[..., :3], rtol=1e-3, atol=1e-6)


def test_transparent_areas_do_not_darken_their_neighbours(lighting):
    # Opaque mid-tone on the left, fully transparent on the right. Without care, the
    # "black" transparent half would read as deep shadow and give the opaque pixels near
    # the boundary an extra lift.
    rgb = np.full((200, 200, 3), 0.1, np.float32)
    alpha = np.zeros((200, 200), np.float32)
    alpha[:, :100] = 1
    out = run(lighting, with_alpha(rgb, alpha), shadows=100)
    row = out[100, :100, 0]
    assert row[95:].max() == pytest.approx(row[:20].mean(), rel=2e-3)


@pytest.fixture
def small_grid(lighting, monkeypatch):
    """Shrink the base-layer grid so small test images take the subsampled path."""
    monkeypatch.setitem(lighting.run.__globals__, "BASE_GRID", 50)


def test_subsampled_base_matches_across_scales(lighting, small_grid):
    full = two_tone(size=400)  # grid step 8
    small = full.reshape(200, 2, 200, 2, 3).mean(axis=(1, 3))  # grid step 4
    values = {"shadows": 80, "highlights": -60}
    out_full = evaluate(lighting, [full], values, scale=1.0)
    out_small = evaluate(lighting, [small], values, scale=0.5)
    down = out_full.reshape(200, 2, 200, 2, 3).mean(axis=(1, 3))
    np.testing.assert_allclose(out_small[20:-20, 20:-20], down[20:-20, 20:-20], rtol=0.05)


def test_subsampled_base_keeps_edges_and_texture(lighting, small_grid):
    img = two_tone(size=400)
    ref = run(lighting, img, tone_map="display")
    out = run(lighting, img, shadows=100, tone_map="display")
    gain = (out / ref)[200, :, 1]
    # Full lift up to a few pixels from the edge, none a few pixels past it: the edge
    # stays sharp although the base was computed on an 8× smaller grid.
    assert gain[150:190].min() > 2.0 and gain[210:250].max() < 1.1
    cv = lambda a: a.std() / a.mean()  # noqa: E731
    assert cv(out[100:300, 40:120, 1]) == pytest.approx(cv(ref[100:300, 40:120, 1]), rel=0.15)


def test_subsampled_base_ignores_transparent_neighbours(lighting, small_grid):
    rgb = np.full((400, 400, 3), 0.1, np.float32)
    alpha = np.zeros((400, 400), np.float32)
    alpha[:, :200] = 1
    out = run(lighting, with_alpha(rgb, alpha), shadows=100)
    row = out[200, :200, 0]
    assert row[190:].max() == pytest.approx(row[:40].mean(), rel=2e-3)


def test_a_vector_input_is_rejected(lighting):
    with pytest.raises(AlgorithmError, match="expects image, got vector"):
        run(lighting, np.ones((10, 10, 2), np.float32), shadows=10)


def test_a_scalar_input_is_adjusted_as_grey(lighting):
    out = run(lighting, np.full((10, 10), 0.5, np.float32), shadows=10)
    assert out.shape == (10, 10, 3)
    np.testing.assert_allclose(out[..., 0], out[..., 2], atol=1e-5)


def test_tone_map_default_depends_on_the_kind_of_input(lighting):
    assert lighting.defaults("display")["tone_map"] == "display"
    assert lighting.defaults("scene")["tone_map"] == "adobe"
