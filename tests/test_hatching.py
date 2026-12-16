"""Hatching."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.filters import orientation, structure_tensor
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def hatch():
    a = algorithms.load_file(algorithms.default_algorithms_dir() / "hatching.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


def run(alg, tone, field, scale=1.0, **values):
    vals = {k: v.default for k, v in alg.params.items()}
    vals.update({"wobble": 0.0, **values})
    return evaluate(alg, [tone, field], vals, scale)


def flow(h, w, degrees=0.0, length=2.0):
    """A constant field pointing `degrees` counter-clockwise on screen."""
    r = np.radians(degrees)
    out = np.empty((h, w, 2), np.float32)
    out[..., 0], out[..., 1] = length * np.cos(r), -length * np.sin(r)
    return out


def coverage(ink):
    return float(ink[..., 3].mean())


def test_white_gets_no_ink_and_black_gets_every_layer(hatch):
    f = flow(120, 160)
    white = run(hatch, np.ones((120, 160), np.float32), f)
    assert white.shape == (120, 160, 4) and white.dtype == np.float32
    assert white.max() == 0
    one = coverage(run(hatch, np.zeros((120, 160), np.float32), f, layers=1, spacing=8.0, width=3.0))
    three = coverage(run(hatch, np.zeros((120, 160), np.float32), f, layers=3, spacing=8.0, width=3.0))
    assert 0.15 < one < 0.6
    assert three > one + 0.15


def test_ink_never_decreases_as_the_tone_darkens(hatch):
    f = flow(100, 140, 30.0)
    cov = [coverage(run(hatch, np.full((100, 140), v, np.float32), f, spacing=6.0, width=2.0, seed=4))
           for v in np.linspace(1, 0, 11)]
    assert all(b >= a - 0.01 for a, b in zip(cov, cov[1:])), cov
    assert cov[-1] > cov[2] + 0.2


def test_strokes_run_along_the_field_and_angles_turn_the_layers(hatch):
    dark = np.zeros((160, 160), np.float32)

    def stroke_degrees(ink):
        # Strokes are where the ink's gradient is weakest: the structure tensor's edges.
        angle, coherence, _ = orientation(*structure_tensor(ink[..., 3], 1.0, 8.0))
        a = (np.degrees(-(angle + np.pi / 2)) % 180)[20:-20, 20:-20]
        return np.median(a), np.median(coherence[20:-20, 20:-20])

    for deg in (0.0, 60.0, 135.0):
        a, coh = stroke_degrees(run(hatch, dark, flow(160, 160, deg), layers=1, spacing=8.0, width=3.0,
                                    length=400.0, gap=0.0))
        assert min(abs(a - deg), 180 - abs(a - deg)) < 4 and coh > 0.3
    # A second layer turned by 90° on its own, with the first layer white: tone in its band only.
    two = run(hatch, dark, flow(160, 160, 0.0), layers=2, angle_2=90.0, spacing=8.0, width=3.0, length=400.0,
              gap=0.0, tone_range=[0.0, 1.0])
    one = run(hatch, dark, flow(160, 160, 0.0), layers=1, spacing=8.0, width=3.0, length=400.0, gap=0.0)
    second = 1 - (1 - two[..., 3]) / np.maximum(1 - one[..., 3], 1e-3)  # same seed: layer 1 matches
    a, _ = stroke_degrees(np.dstack([second] * 4))
    assert min(abs(a - 90), 180 - abs(a - 90)) < 4


def test_proxy_and_full_scale_have_the_same_amount_of_ink(hatch):
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tone = np.clip(xx / w, 0, 1)                              # dark on the left, white on the right
    full = run(hatch, tone, flow(h, w, 20.0, 4.0), 1.0, spacing=8.0, width=3.0)
    proxy = run(hatch, fields.resize(tone, w // 2, h // 2), flow(h // 2, w // 2, 20.0, 2.0), 0.5,
                spacing=8.0, width=3.0)
    # Compare the ink in vertical bands across the ramp.
    bands_full = full[..., 3].reshape(h, 8, w // 8).mean(axis=(0, 2))
    bands_proxy = proxy[..., 3].reshape(h // 2, 8, w // 16).mean(axis=(0, 2))
    np.testing.assert_allclose(bands_proxy, bands_full, atol=0.06)


def test_the_same_seed_gives_the_same_strokes(hatch):
    rng = np.random.default_rng(0)
    tone = rng.random((80, 90)).astype(np.float32)
    f = flow(80, 90, 10.0)
    a, b = run(hatch, tone, f, seed=3, wobble=1.0), run(hatch, tone, f, seed=3, wobble=1.0)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, run(hatch, tone, f, seed=4, wobble=1.0))


def test_ink_is_premultiplied_colour_and_an_rgba_tones_alpha_limits_it(hatch):
    tone = np.zeros((60, 80, 4), np.float32)
    tone[..., 3] = 1
    tone[:, 40:, 3] = 0                    # the right half is transparent
    ink = run(hatch, tone, flow(60, 80), color=[1.0, 0.5, 0.0], spacing=6.0)
    assert ink[:, 44:, 3].max() == 0 and ink[:, :36, 3].mean() > 0.2
    np.testing.assert_allclose(ink[..., 0], ink[..., 3], atol=1e-6)
    np.testing.assert_allclose(ink[..., 2], 0, atol=1e-6)
