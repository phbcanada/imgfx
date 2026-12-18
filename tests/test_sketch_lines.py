"""Sketch Lines."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.filters import orientation, structure_tensor
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def sketch():
    a = algorithms.load_file(algorithms.default_algorithms_dir() / "sketch_lines.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


def run(alg, image, tone, field, scale=1.0, **values):
    vals = {k: v.default for k, v in alg.params.items()}
    vals.update({"angle_jitter": 0.0, "width_jitter": 0.0, **values})
    out = evaluate(alg, [image, tone, field], vals, scale)
    return getattr(out, "array", out)


def flow(h, w, degrees=0.0, length=2.0):
    """A constant field pointing `degrees` counter-clockwise on screen."""
    r = np.radians(degrees)
    out = np.empty((h, w, 2), np.float32)
    out[..., 0], out[..., 1] = length * np.cos(r), -length * np.sin(r)
    return out


def paper(h, w):
    return np.ones((h, w, 3), np.float32)


def ink(out):
    """Ink coverage of a result drawn in black over white paper."""
    return 1 - out[..., :3].mean(-1)


def stroke_angle(cover):
    """The strokes' median direction (degrees counter-clockwise, 0–180) and coherence:
    strokes run across the ink's gradient."""
    angle, coherence, _ = orientation(*structure_tensor(cover.astype(np.float32), 1.0, 8.0))
    return float(np.median(np.degrees(-(angle + np.pi / 2)) % 180)), float(np.median(coherence))


def test_lighter_than_threshold_leaves_the_image(sketch):
    h, w = 120, 160
    img = np.random.default_rng(0).random((h, w, 3)).astype(np.float32)
    out = run(sketch, img, np.full((h, w), 0.7, np.float32), flow(h, w), threshold=0.6)
    np.testing.assert_array_equal(out, img)


def test_dark_tone_gets_lines_and_more_ink_when_darker(sketch):
    h, w = 200, 200
    cover = [ink(run(sketch, paper(h, w), np.full((h, w), t, np.float32), flow(h, w))).mean()
             for t in (0.55, 0.45, 0.3, 0.0)]
    assert cover[0] < cover[1] < cover[2] <= cover[3] + 1e-6
    # Full strength: about Width / Spacing of the paper is inked.
    assert 0.15 < cover[3] < 0.4


def test_lines_follow_the_field_turned_by_angle(sketch):
    h, w = 240, 240
    tone = np.zeros((h, w), np.float32)
    for field_deg, angle in ((0, 0), (0, 60), (30, -75)):
        cover = ink(run(sketch, paper(h, w), tone, flow(h, w, field_deg), angle=angle))
        got, coherence = stroke_angle(cover[20:-20, 20:-20])
        want = (field_deg + angle) % 180
        err = min(abs(got - want), 180 - abs(got - want))
        assert err < 5, (field_deg, angle, got)
        assert coherence > 0.3


def test_angle_jitter_bends_lines_smoothly(sketch):
    h, w = 600, 600
    tone = np.zeros((h, w), np.float32)
    straight = ink(run(sketch, paper(h, w), tone, flow(h, w), length=60.0))
    bent = ink(run(sketch, paper(h, w), tone, flow(h, w), length=60.0, angle_jitter=10.0))
    assert not np.allclose(straight, bent)
    # Still lines of the same density, not a tangle, leaning off the field by about
    # the jitter (smooth noise: a whole region may lean by up to about twice it).
    assert abs(bent.mean() / straight.mean() - 1) < 0.1
    got, coherence = stroke_angle(bent[20:-20, 20:-20])
    assert min(got, 180 - got) < 25 and coherence > 0.3


def test_width_jitter_varies_widths_not_amount(sketch):
    h, w = 600, 600
    tone = np.zeros((h, w), np.float32)
    even = ink(run(sketch, paper(h, w), tone, flow(h, w), length=60.0))
    varied = ink(run(sketch, paper(h, w), tone, flow(h, w), length=60.0, width_jitter=0.8))
    assert not np.allclose(even, varied)
    assert abs(varied.mean() / even.mean() - 1) < 0.1


def test_ink_is_composited_over_the_image(sketch):
    h, w = 160, 160
    tone = np.zeros((h, w), np.float32)
    red = [1.0, 0.0, 0.0]
    out = run(sketch, paper(h, w), tone, flow(h, w), color=[1.0, 0.0, 0.0])
    # White paper under red ink: red stays 1, green and blue drop where there is ink.
    assert np.allclose(out[..., 0], 1, atol=1e-5)
    assert out[..., 1].min() < 0.1
    # An rgba image: alpha rises where there is ink, colour stays premultiplied.
    clear = np.zeros((h, w, 4), np.float32)
    out = run(sketch, clear, tone, flow(h, w), color=red)
    assert out.shape == (h, w, 4)
    assert out[..., 3].max() > 0.9
    np.testing.assert_allclose(out[..., 0], out[..., 3], atol=1e-5)
    assert np.allclose(out[..., 1:3], 0)


def test_tone_alpha_limits_the_ink(sketch):
    h, w = 160, 160
    tone = np.zeros((h, w, 4), np.float32)
    tone[:, : w // 2, 3] = 1  # left half opaque black, right half transparent
    cover = ink(run(sketch, paper(h, w), tone, flow(h, w)))
    assert cover[:, : w // 2 - 10].mean() > 0.1
    assert cover[:, w // 2 + 2:].max() == 0


def test_proxy_matches_full_scale_in_amount(sketch):
    h, w = 400, 400
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tone = (xx / w).astype(np.float32)
    full = ink(run(sketch, paper(h, w), tone, flow(h, w, 20), angle_jitter=8.0, width_jitter=0.3))
    small_tone = fields.resize(tone, 200, 200)
    small_flow = flow(200, 200, 20)
    proxy = ink(run(sketch, paper(200, 200), small_tone, small_flow, scale=0.5, angle_jitter=8.0,
                    width_jitter=0.3))
    for band in range(4):
        a = full[:, band * 100:(band + 1) * 100].mean()
        b = proxy[:, band * 50:(band + 1) * 50].mean()
        assert abs(a - b) < 0.06, (band, a, b)


def test_seed_repeats_and_changes(sketch):
    h, w = 160, 160
    tone = np.full((h, w), 0.4, np.float32)
    a = run(sketch, paper(h, w), tone, flow(h, w), seed=3, angle_jitter=10.0)
    b = run(sketch, paper(h, w), tone, flow(h, w), seed=3, angle_jitter=10.0)
    c = run(sketch, paper(h, w), tone, flow(h, w), seed=4, angle_jitter=10.0)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_softness_rolls_strokes_off_from_the_centre(sketch):
    h, w = 200, 200
    tone = np.zeros((h, w), np.float32)
    hard = ink(run(sketch, paper(h, w), tone, flow(h, w), width=8.0, spacing=24.0, taper=0.0))
    soft = ink(run(sketch, paper(h, w), tone, flow(h, w), width=8.0, spacing=24.0, taper=0.0, softness=1.0))
    half = ink(run(sketch, paper(h, w), tone, flow(h, w), width=8.0, spacing=24.0, taper=0.0, softness=0.5))
    # Same strokes, lighter: about half as heavy at 1, in between at 0.5.
    assert 0.35 < soft.mean() / hard.mean() < 0.65
    assert soft.mean() < half.mean() < hard.mean()
    # A hard stroke is solid across most of its width; a soft one peaks only at its centre.
    col = slice(60, 140)
    hard_rows, soft_rows = hard[:, col].mean(1), soft[:, col].mean(1)
    assert (hard_rows > 0.95).sum() >= 4 * (soft_rows > 0.95).sum()
    assert soft_rows.max() > 0.9


def test_opacity_scales_the_ink(sketch):
    h, w = 200, 200
    tone = np.zeros((h, w), np.float32)
    full = ink(run(sketch, paper(h, w), tone, flow(h, w)))
    part = ink(run(sketch, paper(h, w), tone, flow(h, w), opacity=0.4))
    none = run(sketch, paper(h, w), tone, flow(h, w), opacity=0.0)
    assert full.max() > 0.9
    np.testing.assert_allclose(part, 0.4 * full, atol=1e-5)
    np.testing.assert_array_equal(none, paper(h, w))


def test_lights_mirrors_darks(sketch):
    h, w = 200, 200
    ramp = np.tile(np.linspace(0, 1, w, dtype=np.float32), (h, 1))
    lights = run(sketch, paper(h, w), ramp, flow(h, w), draw="lights", threshold=0.4)
    darks = run(sketch, paper(h, w), 1 - ramp, flow(h, w), draw="darks", threshold=0.6)
    np.testing.assert_allclose(lights, darks, atol=1e-6)
    # Ink where the tone is light, none where it is dark.
    cover = ink(lights)
    assert cover[:, : w // 3].max() == 0
    assert cover[:, -w // 5:].mean() > 0.1


def test_wide_strokes_overlap_and_build_up(sketch):
    # Strokes much wider than their spacing (and wider than half their length) still
    # show, and overlapping soft strokes add up as ink rather than cutting each other off.
    h, w = 300, 300
    tone = np.zeros((h, w), np.float32)
    wide = ink(run(sketch, paper(h, w), tone, flow(h, w), width=60.0, spacing=20.0, length=60.0, taper=0.0))
    assert wide[40:-40, 40:-40].mean() > 0.95
    soft = ink(run(sketch, paper(h, w), tone, flow(h, w), width=60.0, spacing=20.0, length=200.0, taper=0.0,
                   softness=1.0))
    # A lone soft stroke averages about half across its width; overlapping ones fill in.
    assert soft[40:-40, 40:-40].mean() > 0.85
    # Each stroke is drawn at Opacity, so overlapping strokes build up past it.
    faint = ink(run(sketch, paper(h, w), tone, flow(h, w), width=60.0, spacing=20.0, length=200.0, taper=0.0,
                    softness=1.0, opacity=0.3))
    assert faint.max() > 0.5
    assert np.all(faint <= soft + 1e-6)
