"""Height-field lighting: imgfx.heightfield, Relight, Depth Darkening."""

import numpy as np
import pytest

from imgfx import algorithms, fields, heightfield
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("relight", "depth_darkening"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def run(alg, inputs, scale=1.0, **values):
    return evaluate(alg, inputs, values, scale)


def step(h, w, x0, near=1.0, far=0.0):
    """Depth that is `near` for x < x0 and `far` beyond."""
    d = np.full((h, w), far, np.float32)
    d[:, :x0] = near
    return d


def grey(h, w, alpha=False):
    img = np.full((h, w, 4 if alpha else 3), 0.5, np.float32)
    if alpha:
        img[..., 3] = 1.0
    return img


# --- heightfield ---------------------------------------------------------------

def test_light_vector_follows_screen_angles():
    np.testing.assert_allclose(heightfield.light_vector(0, 0), [1, 0, 0], atol=1e-6)
    np.testing.assert_allclose(heightfield.light_vector(90, 0), [0, -1, 0], atol=1e-6)   # up on screen
    np.testing.assert_allclose(heightfield.light_vector(0, 90), [0, 0, 1], atol=1e-6)


def test_normals_lean_downhill():
    h = np.tile(np.arange(20, dtype=np.float32), (10, 1))   # rising to the right
    n = heightfield.normals(h)
    assert np.all(n[..., 0] < 0) and np.allclose(n[..., 1], 0) and np.all(n[..., 2] > 0)


def test_step_casts_its_shadow_away_from_the_light():
    h = step(40, 200, 100) * 50                     # a 50 px cliff on the left half
    lit = heightfield.shadows(h, 180, 30, 400, 0)   # light from the left, low
    assert lit[20, 105] < 0.05                       # at the foot of the cliff: shadow
    assert lit[20, 199] > 0.95                       # 50 / tan 30° ≈ 87 px: lit again
    assert np.all(lit[:, :95] > 0.95)                # the top is lit
    lit_right = heightfield.shadows(h, 0, 30, 400, 0)
    assert np.all(lit_right > 0.95)                  # light from the right: nothing in the way


def test_light_size_softens_the_shadow_edge():
    h = step(40, 300, 100) * 50
    hard = heightfield.shadows(h, 180, 30, 400, 0)[20]
    soft = heightfield.shadows(h, 180, 30, 400, 20)[20]
    partial = lambda r: np.count_nonzero((r > 0.05) & (r < 0.95))
    assert partial(soft) > partial(hard) + 10


def test_unsharp_is_positive_behind_an_edge():
    d = step(30, 100, 50)
    dd = heightfield.unsharp(d, 5)
    assert dd[15, 52] > 0.2 and dd[15, 47] < -0.2
    assert abs(dd[15, 5]) < 1e-3 and abs(dd[15, 95]) < 1e-3


# --- Relight -------------------------------------------------------------------

def test_relight_neutral_settings_give_the_image_back(algs):
    img = np.random.default_rng(0).random((30, 40, 4)).astype(np.float32)
    out = run(algs["relight"], [img, step(30, 40, 20)], ambient=1.0, diffuse=0.0, occlusion=0.0)
    np.testing.assert_allclose(out, img, atol=1e-6)


def test_relight_flat_surface_is_lit_evenly(algs):
    out = run(algs["relight"], [grey(20, 30), np.full((20, 30), 0.5, np.float32)],
              ambient=0.4, diffuse=1.0, light_elevation=30.0)
    np.testing.assert_allclose(out, 0.5 * (0.4 + 0.5), atol=1e-4)


def test_relight_shadow_falls_behind_the_near_side(algs):
    out = run(algs["relight"], [grey(40, 200), step(40, 200, 100)], relief=50.0, smooth=0.0,
              light_azimuth=180.0, light_elevation=30.0, light_size=0.0, occlusion=0.0, ambient=0.2)
    assert out[20, 110, 0] < 0.2 and out[20, 190, 0] > 0.3


def test_relight_keeps_alpha_and_transparency(algs):
    img = grey(20, 30, alpha=True)
    img[:, :10] = 0
    img[:, 10:15, 3] = 0.5
    img[:, 10:15, :3] *= 0.5
    out = run(algs["relight"], [img, step(20, 30, 15)], specular=2.0)
    np.testing.assert_array_equal(out[..., 3], img[..., 3])
    assert np.all(out[:, :10] == 0)


def test_relight_proxy_matches_full_render(algs):
    """Same picture at half scale as at full (spatial parameters scale)."""
    y, x = np.mgrid[0:400, 0:400].astype(np.float32)
    depth = np.clip(1 - np.hypot(x - 200, y - 200) / 120, 0, 1).astype(np.float32)
    img = np.full((400, 400, 3), 0.5, np.float32)
    values = dict(relief=200.0, smooth=2.0, light_size=4.0, shadow_length=300.0)
    full = run(algs["relight"], [img, depth], 1.0, **values)
    half = run(algs["relight"], [fields.resize(img, 200, 200), fields.resize(depth, 200, 200)], 0.5, **values)
    assert np.mean(np.abs(fields.resize(full, 200, 200) - half)) < 0.01


# --- Depth Darkening -----------------------------------------------------------

def test_depth_darkening_darkens_only_behind_edges(algs):
    img = grey(30, 100)
    out = run(algs["depth_darkening"], [img, step(30, 100, 50)], radius=5.0, darken=3.0)
    assert out[15, 52, 0] < 0.3                      # far side of the edge
    np.testing.assert_allclose(out[15, :50], 0.5, atol=1e-4)   # near side untouched
    np.testing.assert_allclose(out[15, 90:], 0.5, atol=1e-3)   # far from the edge


def test_depth_darkening_flat_depth_changes_nothing(algs):
    img = np.random.default_rng(1).random((20, 30, 4)).astype(np.float32)
    out = run(algs["depth_darkening"], [img, np.full((20, 30), 0.3, np.float32)], brighten=2.0)
    np.testing.assert_allclose(out, img, atol=1e-5)


def test_depth_darkening_tint_and_brighten(algs):
    img = grey(30, 100, alpha=True)
    out = run(algs["depth_darkening"], [img, step(30, 100, 50)], radius=5.0, darken=20.0,
              brighten=2.0, tint=[1.0, 0.0, 0.0])
    assert out[15, 51, 0] > 0.9 and out[15, 51, 1] < 0.1   # shadow tinted red
    assert out[15, 48, 1] > 0.55                           # halo on the near side
    np.testing.assert_array_equal(out[..., 3], img[..., 3])
