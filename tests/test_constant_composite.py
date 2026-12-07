"""Constant generator and the Composite operator."""

import numpy as np
import pytest

from imgfx import algorithms, color
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("constant", "composite"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def test_constant_is_linear_and_premultiplied(algs):
    c = evaluate(algs["constant"], [], {"color": [1.0, 0.5, 0.0], "opacity": 0.5}, 1.0, canvas=(30, 20))
    assert c.shape == (20, 30, 4) and c.dtype == np.float32 and c.flags.writeable
    half = float(color.srgb_to_linear(np.float32(0.5)))
    assert np.allclose(c[7, 3], [0.5, 0.5 * half, 0.0, 0.5])


def composite(algs, fg, bg, **values):
    return evaluate(algs["composite"], [fg, bg], values, 1.0)


def rgba(r, g, b, a, shape=(4, 4)):
    """Premultiplied rgba from straight colour and alpha."""
    return np.broadcast_to(np.array([r * a, g * a, b * a, a], np.float32), (*shape, 4)).copy()


def test_over_opaque_rgb_foreground_hides_background(algs):
    bg = np.full((10, 12, 3), 0.2, np.float32)
    fg = np.full((10, 12, 3), 0.8, np.float32)
    out = composite(algs, fg, bg)
    assert out.shape == (10, 12, 4) and np.allclose(out[..., :3], 0.8) and np.allclose(out[..., 3], 1)


def test_porter_duff_modes(algs):
    fg = rgba(0, 0, 1, 0.5)   # blue at 50 % coverage
    bg = rgba(1, 0, 0, 0.6)   # red at 60 % coverage
    expected = {
        "over":    [0.6 * 0.5, 0, 0.5, 0.5 + 0.6 * 0.5],
        "inside":  [0, 0, 0.5 * 0.6, 0.5 * 0.6],
        "outside": [0, 0, 0.5 * 0.4, 0.5 * 0.4],
        "atop":    [0.6 * 0.5, 0, 0.5 * 0.6, 0.6],
    }
    for mode, want in expected.items():
        assert np.allclose(composite(algs, fg, bg, mode=mode)[0, 0], want), mode


def test_modes_with_an_opaque_rgb_background(algs):
    fg = rgba(0, 0, 1, 0.5)
    bg = np.ones((4, 4, 3), np.float32)
    assert np.allclose(composite(algs, fg, bg)[0, 0], [0.5, 0.5, 1.0, 1.0])
    assert np.allclose(composite(algs, fg, bg, mode="inside")[0, 0], fg[0, 0])
    assert np.allclose(composite(algs, fg, bg, mode="outside"), 0)
    assert np.allclose(composite(algs, fg, bg, mode="atop")[0, 0], [0.5, 0.5, 1.0, 1.0])


def test_fitted_images_leave_the_rest_transparent(algs):
    bg = np.full((10, 20, 3), 0.3, np.float32)
    fg = np.full((10, 10, 3), 0.9, np.float32)
    canvas = (20, 10)  # the graph passes the canvas: here the background's size
    out = evaluate(algs["composite"], [fg, bg], {"align": "fit"}, 1.0, canvas=canvas)
    assert np.allclose(out[5, 10], [0.9, 0.9, 0.9, 1]) and np.allclose(out[5, 0], [0.3, 0.3, 0.3, 1])
    # Inside: only where both are; the background beside the fitted foreground is dropped.
    inside = evaluate(algs["composite"], [fg, bg], {"align": "fit", "mode": "inside"}, 1.0, canvas=canvas)
    assert np.allclose(inside[5, 10], [0.9, 0.9, 0.9, 1]) and np.allclose(inside[5, 0], 0)


@pytest.mark.parametrize("mode, expected", [
    ("over", 0.2 + 0.6 - 0.2 * 0.6), ("inside", 0.2 * 0.6), ("outside", 0.2 * 0.4), ("atop", 0.6),
])
def test_two_mattes_give_a_matte(algs, mode, expected):
    a = np.full((4, 4), 0.2, np.float32)
    b = np.full((4, 4), 0.6, np.float32)
    out = composite(algs, a, b, mode=mode)
    assert out.shape == (4, 4) and out.dtype == np.float32 and np.allclose(out, expected)


def test_a_matte_with_an_image(algs):
    photo = np.full((4, 4, 3), 0.5, np.float32)
    matte = np.zeros((4, 4), np.float32)
    matte[:, 2:] = 1.5  # clipped to full coverage
    cut = composite(algs, photo, matte, mode="inside")  # the photo, cut out by the matte
    assert cut.shape == (4, 4, 4)
    assert np.allclose(cut[:, 2:], [0.5, 0.5, 0.5, 1]) and np.allclose(cut[:, :2], 0)
    shadow = composite(algs, np.clip(matte, 0, 1) * 0.5, photo)  # a half-strength matte over an image darkens it
    assert np.allclose(shadow[:, 2:], [0.25, 0.25, 0.25, 1]) and np.allclose(shadow[:, :2], [0.5, 0.5, 0.5, 1])


def test_multiply(algs):
    fg = rgba(0.5, 1, 0.2, 0.5)
    bg = rgba(0.8, 0.4, 1, 0.6)
    # Premultiplied: fg*bg + fg*(1 - aB) + bg*(1 - aF); alpha as over.
    want = [0.25 * 0.48 + 0.25 * 0.4 + 0.48 * 0.5,
            0.5 * 0.24 + 0.5 * 0.4 + 0.24 * 0.5,
            0.1 * 0.6 + 0.1 * 0.4 + 0.6 * 0.5,
            0.5 + 0.6 - 0.3]
    assert np.allclose(composite(algs, fg, bg, mode="multiply")[0, 0], want)
    # Opaque images multiply channel by channel.
    a = np.full((4, 4, 3), [0.5, 0.2, 1.0], np.float32)
    b = np.full((4, 4, 3), 0.6, np.float32)
    assert np.allclose(composite(algs, a, b, mode="multiply")[0, 0], [0.3, 0.12, 0.6, 1])


def test_multiply_by_a_matte_scales_the_image(algs):
    photo = rgba(0.8, 0.4, 0.2, 1)
    matte = np.full((4, 4), 0.5, np.float32)
    for fg, bg in ((matte, photo), (photo, matte)):
        assert np.allclose(composite(algs, fg, bg, mode="multiply")[0, 0], [0.4, 0.2, 0.1, 1])
    two = composite(algs, matte, np.full((4, 4), 0.6, np.float32), mode="multiply")
    assert two.shape == (4, 4) and np.allclose(two, 0.3)


def test_add(algs):
    fg = rgba(0.5, 1, 0.2, 0.5)
    bg = rgba(0.8, 0.4, 1, 0.6)
    # Premultiplied sum; alpha summed and capped at 1.
    assert np.allclose(composite(algs, fg, bg, mode="add")[0, 0], [0.25 + 0.48, 0.5 + 0.24, 0.1 + 0.6, 1.0])
    # Opaque images add without clipping (scene-referred).
    a = np.full((4, 4, 3), [0.5, 0.2, 1.0], np.float32)
    b = np.full((4, 4, 3), 0.6, np.float32)
    assert np.allclose(composite(algs, a, b, mode="add")[0, 0], [1.1, 0.8, 1.6, 1])
    # A transparent foreground leaves the background unchanged.
    assert np.allclose(composite(algs, rgba(1, 1, 1, 0), bg, mode="add"), bg)


def test_add_a_matte_brightens_the_image(algs):
    photo = rgba(0.4, 0.2, 0.1, 1)
    matte = np.full((4, 4), 0.25, np.float32)
    assert np.allclose(composite(algs, matte, photo, mode="add")[0, 0], [0.65, 0.45, 0.35, 1])
    two = composite(algs, matte, np.full((4, 4), 0.9, np.float32), mode="add")
    assert two.shape == (4, 4) and np.allclose(two, 1.15)


def test_opacity_fades_the_foreground(algs):
    fg = rgba(1, 0, 0, 1)
    bg = rgba(0, 0, 1, 1)
    assert np.allclose(composite(algs, fg, bg, opacity=0.25)[0, 0], [0.25, 0, 0.75, 1])
    assert np.allclose(composite(algs, fg, bg, opacity=0.0), bg)
    assert np.allclose(composite(algs, fg, bg, mode="add", opacity=0.5)[0, 0], [0.5, 0, 1, 1])
    a = np.full((4, 4, 3), 0.5, np.float32)
    b = np.full((4, 4, 3), 0.8, np.float32)
    # Multiply fades evenly between the background and the full product.
    assert np.allclose(composite(algs, a, b, mode="multiply", opacity=0.5)[0, 0, :3], 0.5 * 0.8 + 0.5 * 0.4)
    m, n = np.full((4, 4), 0.5, np.float32), np.full((4, 4), 0.8, np.float32)
    assert np.allclose(composite(algs, m, n, mode="multiply", opacity=0.5), 0.6)
    assert np.allclose(composite(algs, m, n, opacity=0.5), 0.25 + 0.8 * 0.75)  # soft union
    assert np.allclose(composite(algs, fg, bg, mode="inside", opacity=0.5)[0, 0], [0.5, 0, 0, 0.5])
