"""Line Drawing (flow-based difference of Gaussians), Kuwahara and Refine Mask."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.color import oklab_to_rgb, rgb_to_oklab
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("line_drawing", "kuwahara", "refine_mask"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def run(alg, inputs, scale=1.0, **values):
    values = {**{k: p.default for k, p in alg.params.items()}, **values}
    return evaluate(alg, inputs, values, scale)


def ink(alg, inputs, scale=1.0, **values):
    """Line Drawing's ink coverage (its alpha)."""
    return run(alg, inputs, scale, **values)[..., 3]


def grey(lightness):
    """Linear rgb of a neutral grey with this OKLab lightness."""
    return oklab_to_rgb(np.array([lightness, 0, 0], np.float32))


def disc(size=200, radius=0.3, inside=0.3, outside=0.8):
    yy, xx = np.mgrid[0:size, 0:size]
    r = np.hypot(xx - size / 2 + 0.5, yy - size / 2 + 0.5)
    img = np.empty((size, size, 3), np.float32)
    img[:] = grey(outside)
    img[r < radius * size] = grey(inside)
    return img, r


def lightness(img):
    return rgb_to_oklab(np.maximum(img[..., :3], 0))[..., 0]


# --- Line Drawing --------------------------------------------------------------------

def test_line_drawing_inks_the_dark_side_of_edges_only(algs):
    img, r = disc()
    out = ink(algs["line_drawing"], [img], width=1.5, length=4.0, smooth=4.0)
    ring = (r > 60 - 4) & (r < 60)   # just inside the dark disc
    assert out[ring].mean() > 0.8
    assert out[r > 70].max() < 1e-3          # flat light area
    assert out[r < 50].max() < 1e-3          # flat dark area
    assert out[(r > 60.5) & (r < 64)].mean() < 0.1  # the light side of the edge


def test_line_drawing_threshold_is_a_lightness_contrast(algs):
    img, r = disc(inside=0.75, outside=0.8)   # contrast 0.05
    weak = ink(algs["line_drawing"], [img], width=1.5, threshold=0.07)
    strong = ink(algs["line_drawing"], [img], width=1.5, threshold=0.03)
    assert weak.max() == 0
    assert strong.max() > 0.3


def test_line_drawing_follows_alpha(algs):
    img, r = disc()
    rgba = np.concatenate([img, np.ones((*img.shape[:2], 1), np.float32)], axis=2)
    rgba[:, :100] = 0
    out = ink(algs["line_drawing"], [rgba], width=1.5)
    assert out[:, :100].max() == 0


def test_line_drawing_looks_the_same_at_proxy_and_full_resolution(algs):
    img, _ = disc(400, inside=0.2)
    values = {"width": 4.0, "length": 12.0, "smooth": 12.0}
    full = ink(algs["line_drawing"], [img], **values)
    proxy = ink(algs["line_drawing"], [fields.resize(img, 200, 200)], 0.5, **values)
    assert abs(fields.resize(full, 200, 200).mean() - proxy.mean()) < 0.005
    assert np.abs(fields.resize(full, 200, 200) - proxy).mean() < 0.02


def test_line_drawing_softness_keeps_the_core_dark_and_rolls_off_the_sides(algs):
    img = np.full((60, 120, 3), 0.6, np.float32)
    img[:, 60:] = 0.05
    hard = run(algs["line_drawing"], [img], width=4.0, sharpness=100)[30, :, 3]
    soft = run(algs["line_drawing"], [img], width=4.0, sharpness=100, softness=1.0)[30, :, 3]
    assert hard.max() > 0.99 and soft.max() > 0.99         # just as dark at the centre
    assert ((hard > 0.05) & (hard < 0.9)).sum() <= 1          # hard-sided
    assert ((soft > 0.05) & (soft < 0.9)).sum() >= 5          # a gradual fade
    assert soft.sum() < hard.sum()


def test_line_drawing_ink_is_premultiplied_colour(algs):
    img, r = disc()
    out = run(algs["line_drawing"], [img], width=1.5, color=[1.0, 0.5, 0.0])
    a = out[..., 3]
    np.testing.assert_allclose(out[..., 0], a, atol=1e-6)
    np.testing.assert_allclose(out[..., 1], a * 0.21404114, atol=1e-5)  # sRGB 0.5 is linear 0.214
    np.testing.assert_allclose(out[..., 2], 0, atol=1e-6)


# --- Kuwahara -------------------------------------------------------------------------

def noisy_halves(size=120, seed=0):
    """Left half dark, right half light, with noise; returns (image, clean lightness)."""
    clean = np.full((size, size), 0.4, np.float32)
    clean[:, size // 2:] = 0.7
    noise = np.random.default_rng(seed).normal(0, 0.02, (size, size)).astype(np.float32)
    lab = np.stack([clean + noise, np.zeros_like(clean), np.zeros_like(clean)], axis=-1)
    return oklab_to_rgb(lab).astype(np.float32), clean


def test_kuwahara_leaves_a_flat_image_alone(algs):
    img = np.broadcast_to(oklab_to_rgb(np.array([0.6, 0.05, -0.03], np.float32)), (40, 40, 3)).copy()
    out = run(algs["kuwahara"], [img], radius=5.0)
    np.testing.assert_allclose(out, img, atol=1e-5)


@pytest.mark.parametrize("elongation", [0.0, 1.0])
def test_kuwahara_flattens_areas_and_keeps_edges_sharp(algs, elongation):
    img, clean = noisy_halves()
    out = lightness(run(algs["kuwahara"], [img], radius=6.0, elongation=elongation))
    inner = (slice(10, -10), slice(10, 50)), (slice(10, -10), slice(70, -10))
    for region in inner:
        assert out[region].std() < 0.5 * lightness(img)[region].std()
    # Two pixels from the edge, each side is still its own lightness.
    assert abs(out[10:-10, 57].mean() - 0.4) < 0.02
    assert abs(out[10:-10, 62].mean() - 0.7) < 0.02


def test_kuwahara_keeps_alpha_and_ignores_transparent_colour(algs):
    img = np.zeros((60, 60, 4), np.float32)
    img[..., :3] = grey(0.6)
    img[..., 3] = 1
    img[:, 30:] = 0                         # transparent, colour black
    out = run(algs["kuwahara"], [img], radius=6.0)
    np.testing.assert_array_equal(out[..., 3], img[..., 3])
    np.testing.assert_allclose(out[:, :30, :3], img[:, :30, :3], atol=1e-4)


def test_kuwahara_looks_the_same_at_proxy_and_full_resolution(algs):
    img, _ = disc(400, inside=0.3)
    img = img + np.random.default_rng(1).normal(0, 0.01, img.shape).astype(np.float32)
    full = run(algs["kuwahara"], [img], radius=12.0)
    proxy = run(algs["kuwahara"], [fields.resize(img, 200, 200)], 0.5, radius=12.0)
    assert np.abs(lightness(fields.resize(full, 200, 200)) - lightness(proxy)).mean() < 0.01


# --- Refine Mask ------------------------------------------------------------------------

def two_tone(size=200, edge=100, left=(0.3, 0, 0), right=(0.8, 0, 0)):
    lab = np.empty((size, size, 3), np.float32)
    lab[:, :edge] = left
    lab[:, edge:] = right
    return oklab_to_rgb(lab).astype(np.float32)


def test_refine_mask_moves_a_rough_edge_onto_the_image_edge(algs):
    img = two_tone()
    rough = np.zeros((200, 200), np.float32)
    rough[:, 110:] = 1                       # the image's edge is at 100
    out = run(algs["refine_mask"], [rough, img], radius=24.0, edges=0.02)
    assert out[:, :99].max() < 0.1
    # The mask now steps up at the image's edge, not at the rough one.
    assert (out[:, 100] - out[:, 99]).min() > 0.4
    assert np.abs(np.diff(out[:, 101:130], axis=1)).max() < 0.05


def test_refine_mask_keeps_a_constant_mask(algs):
    img = two_tone()
    out = run(algs["refine_mask"], [np.full((200, 200), 0.7, np.float32), img], radius=16.0)
    np.testing.assert_allclose(out, 0.7, atol=1e-4)


def test_refine_mask_colour_guide_separates_equal_lightness(algs):
    img = two_tone(left=(0.6, 0.12, 0), right=(0.6, -0.12, 0))
    rough = np.zeros((200, 200), np.float32)
    rough[:, 110:] = 1
    colour = run(algs["refine_mask"], [rough, img], radius=24.0, edges=0.02, guide="color")
    grey_only = run(algs["refine_mask"], [rough, img], radius=24.0, edges=0.02, guide="lightness")
    assert (colour[:, 100] - colour[:, 99]).min() > 0.4
    assert (grey_only[:, 100] - grey_only[:, 99]).max() < 0.1  # lightness alone sees no edge


def test_refine_mask_looks_the_same_at_proxy_and_full_resolution(algs):
    img, r = disc(400, inside=0.3)
    rough = (r < 0.3 * 400 + 12).astype(np.float32)
    full = run(algs["refine_mask"], [rough, img], radius=32.0)
    proxy = run(algs["refine_mask"], [fields.resize(rough, 200, 200), fields.resize(img, 200, 200)], 0.5,
                radius=32.0)
    assert np.abs(fields.resize(full, 200, 200) - proxy).mean() < 0.01
