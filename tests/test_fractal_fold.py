"""Fractal Fold: a kaleidoscope nested inside itself."""

import cv2
import numpy as np
import pytest

from imgfx import algorithms
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def alg():
    a = algorithms.load_file(algorithms.default_algorithms_dir() / "fractal_fold.py")
    assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
    return a


def run(alg, image, at=1.0, **values):
    return evaluate(alg, [image], values, at)


def noise(h, w, c=3, seed=0):
    return np.random.default_rng(seed).random((h, w, c)).astype(np.float32)


def smooth(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack([np.sin(x / 9) * 0.5 + 0.5, np.cos(y / 13) * 0.5 + 0.5, (x + y) / (h + w)], axis=-1)


def test_symmetry(alg):
    img = noise(40, 40)
    out = run(alg, img, symmetry=4, levels=3, level_size=0.6, twist=7.0, spacing=0.5)
    np.testing.assert_allclose(np.rot90(out), out, atol=1e-4)
    np.testing.assert_allclose(out[:, ::-1], out, atol=1e-4)  # each wedge is mirrored about its middle
    two = run(alg, img, symmetry=2, levels=1)
    np.testing.assert_allclose(two[:, ::-1], two, atol=1e-5)
    np.testing.assert_allclose(two[::-1], two, atol=1e-5)


def test_one_level_is_a_plain_kaleidoscope(alg):
    # With one level and no twist the enlargement is undone straight away: Level size does nothing.
    img = noise(30, 40)
    a = run(alg, img, levels=1, level_size=0.3)
    b = run(alg, img, levels=1, level_size=0.9)
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_source_is_shown_at_the_pivot(alg):
    img = smooth(100, 100)
    for source in ([0.3, 0.6], [0.7, 0.25]):
        # Spacing 0.5 along the middle of a quarter-wedge (22.5° for symmetry 4).
        out = run(alg, img, symmetry=4, levels=3, spacing=0.5, source=source)
        a = np.radians(22.5)
        px, py = 50 + 25 * np.cos(a), 50 - 25 * np.sin(a)
        got = out[int(py), int(px)]
        want = img[int(source[1] * 100 + (int(py) + 0.5 - py)), int(source[0] * 100 + (int(px) + 0.5 - px))]
        np.testing.assert_allclose(got, want, atol=0.02)


def test_pattern_controls_keep_the_source_patch(alg):
    # Changing the pattern keeps the part of the image used in place: its centre
    # moves by less than half its spread, and its area stays within a factor of 2.5.
    img = noise(80, 120)

    def patch(**values):
        used = run(alg, img, show_source=True, **values)[..., 0] == img[..., 0]
        ys, xs = np.nonzero(used)
        return np.array([xs.mean(), ys.mean()]), np.hypot(xs.std(), ys.std()), used.mean()

    centre, spread, area = patch()
    for change in (dict(levels=2), dict(levels=6), dict(level_size=0.4), dict(level_size=0.8),
                   dict(twist=10.0), dict(twist=-20.0)):
        c, _, a = patch(**change)
        assert np.hypot(*(c - centre)) < 0.5 * spread, change
        assert 0.4 < a / area < 2.5, change


def test_show_source_area(alg):
    img = noise(60, 90, 4)
    out = run(alg, img, show_source=True, source_zoom=4.0)
    kept = np.isclose(out[..., :3], img[..., :3]).all(axis=-1)
    assert 0.005 < kept.mean() < 0.2  # a small patch at 4× zoom
    np.testing.assert_allclose(out[..., 3], img[..., 3])  # alpha untouched
    np.testing.assert_allclose(out[~kept][:, :3], img[~kept][:, :3] * 0.15, atol=1e-6)
    wide = run(alg, img, show_source=True, source_zoom=0.25)
    assert np.isclose(wide, img).all(axis=-1).mean() > 0.5  # no gaps between minified lookups


def test_types_are_kept(alg):
    assert run(alg, noise(20, 30, 4)).shape == (20, 30, 4)
    assert run(alg, noise(20, 30)[..., 0]).shape == (20, 30)


def test_small_source_zoom_is_filtered(alg):
    img = noise(60, 60, seed=3)
    out = run(alg, img, levels=2, source_zoom=0.25)
    assert np.isfinite(out).all()
    assert out.std() < 0.5 * img.std()  # averaged over many source pixels


def test_proxy_matches_full_render(alg):
    full_img = smooth(200, 300)
    half_img = cv2.resize(full_img, (150, 100), interpolation=cv2.INTER_AREA)
    values = dict(symmetry=5, levels=4, level_size=0.6, twist=6.0, spacing=0.5, source=[0.4, 0.6])
    full = run(alg, full_img, **values)
    half = run(alg, half_img, at=0.5, **values)
    shrunk = cv2.resize(full, (150, 100), interpolation=cv2.INTER_AREA)
    assert np.abs(half - shrunk).mean() < 0.03


def test_edges(alg):
    img = smooth(60, 80)
    # Source zoom 0.3 reaches far beyond the image: the edge modes differ there.
    base = dict(symmetry=4, levels=2, source=[0.2, 0.3], source_zoom=0.3)
    mirror, clamp = run(alg, img, **base), run(alg, img, **base, edges="clamp")
    assert mirror.shape == clamp.shape == img.shape and not np.allclose(mirror, clamp, atol=1e-3)
    clear = run(alg, img, **base, edges="transparent")
    assert clear.shape == (60, 80, 4)  # rgb gains alpha
    alpha = clear[..., 3]
    assert alpha.min() == 0 and alpha.max() == pytest.approx(1)
    assert ((alpha > 0.01) & (alpha < 0.99)).any()  # anti-aliased borders
    # Where the pattern lands on the image, it matches the other modes (premultiplied colour).
    full = alpha > 0.999
    np.testing.assert_allclose(clear[..., :3][full], mirror[full], atol=1e-4)
    assert np.all(clear[..., :3] <= alpha[..., None] + 1e-5)
    # Scalars become 0 outside, rgba keeps its own alpha inside.
    scalar = run(alg, img[..., 0], **base, edges="transparent")
    assert scalar.ndim == 2 and scalar[alpha == 0].max() == 0
    rgba = np.concatenate([img * 0.5, np.full((60, 80, 1), 0.5, np.float32)], axis=2)
    out = run(alg, rgba, **base, edges="transparent")
    np.testing.assert_allclose(out[..., 3], alpha * 0.5, atol=1e-4)
    shown = run(alg, img, **base, edges="transparent", show_source=True)
    assert shown.shape == img.shape


def test_source_rotate_turns_the_patch_about_source(alg):
    # The patch turned 90° counter-clockwise, on the image turned the same way, reads the same pixels.
    img = smooth(80, 80)
    base = dict(symmetry=5, levels=3, twist=4.0, spacing=0.4, source=[0.5, 0.5], source_zoom=1.5)
    a = run(alg, img, **base)
    b = run(alg, np.ascontiguousarray(np.rot90(img)), **base, source_rotate=90.0)
    np.testing.assert_allclose(a, b, atol=1e-3)
    assert not np.allclose(a, run(alg, img, **base, source_rotate=30.0), atol=1e-2)
