"""Milestone 5 classic extractors: Range Mask, Edge Flow, Texture, Skeleton, Segments,
Voronoi, Reaction-Diffusion."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.color import oklab_to_rgb
from imgfx.pipeline import evaluate

NAMES = ("range_mask", "edge_flow", "texture", "skeleton", "segments", "voronoi", "reaction_diffusion")


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in NAMES:
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def run(alg, inputs, at=1.0, **values):
    return evaluate(alg, inputs, values, at)


def oklch(lightness, chroma, hue_deg, shape=(8, 8)):
    h = np.radians(hue_deg)
    lab = np.array([lightness, chroma * np.cos(h), chroma * np.sin(h)], np.float32)
    return np.broadcast_to(oklab_to_rgb(lab[None, None]), (*shape, 3)).astype(np.float32).copy()


def step_image(size=200, vertical=True):
    img = np.full((size, size, 3), 0.05, np.float32)
    if vertical:
        img[:, size // 2:] = 0.8
    else:
        img[size // 2:] = 0.8
    return img


def label_agreement(a, b):
    """Fraction of pixels whose label in `a` maps to the most common partner label in `b`."""
    pairs = a.astype(np.int64) * (b.max() + 1) + b
    agree = 0
    for la in np.unique(a):
        _, counts = np.unique(pairs[a == la], return_counts=True)
        agree += counts.max()
    return agree / a.size


# --- Range Mask ----------------------------------------------------------------------

def test_range_mask_selects_lightness(algs):
    dark, mid, light = oklch(0.2, 0, 0), oklch(0.5, 0, 0), oklch(0.9, 0, 0)
    img = np.concatenate([dark, mid, light], axis=1)
    out = run(algs["range_mask"], [img], lightness_min=0.4, lightness_max=0.6, lightness_soft=0.05)
    assert out[:, :8].max() < 1e-3 and out[:, 8:16].min() > 0.99 and out[:, 16:].max() < 1e-3


def test_range_mask_selects_hue_and_leaves_out_greys(algs):
    red, blue, grey = oklch(0.6, 0.15, 30), oklch(0.6, 0.15, 265), oklch(0.6, 0.0, 0)
    img = np.concatenate([red, blue, grey], axis=1)
    out = run(algs["range_mask"], [img], hue=30.0, hue_width=40.0, hue_soft=10.0)
    assert out[:, :8].min() > 0.99 and out[:, 8:16].max() < 1e-3 and out[:, 16:].max() < 1e-3
    wrap = run(algs["range_mask"], [oklch(0.6, 0.15, 355)], hue=10.0, hue_width=40.0)
    assert wrap.min() > 0.99  # hue distance wraps around 360°


def test_range_mask_chroma_alpha_and_invert(algs):
    vivid = oklch(0.6, 0.2, 140)
    rgba = np.concatenate([vivid, np.ones((8, 8, 1), np.float32)], axis=2)
    rgba[:, :4] = 0  # transparent left half
    out = run(algs["range_mask"], [rgba], chroma_min=0.1)
    assert out[:, 4:].min() > 0.99 and out[:, :4].max() == 0
    assert run(algs["range_mask"], [vivid], chroma_max=0.05, chroma_soft=0.01, invert=True).min() > 0.99


# --- Edge Flow -----------------------------------------------------------------------

def test_edge_flow_runs_along_edges(algs):
    out = run(algs["edge_flow"], [step_image()], amount=10.0)
    at_edge = out[60:140, 100]
    assert np.abs(at_edge[:, 0]).max() < 0.5 and at_edge[:, 1].min() > 5  # vertical edge: points down
    assert np.abs(out[:, :50]).max() < 0.1  # flat: no flow
    across = run(algs["edge_flow"], [step_image()], amount=10.0, direction="across")
    assert across[100, 100, 0] > 5 and abs(across[100, 100, 1]) < 0.5
    horiz = run(algs["edge_flow"], [step_image(vertical=False)], amount=10.0)
    assert horiz[100, 100, 0] > 5  # horizontal edge: points right


def test_edge_flow_proxy_matches_full_resolution(algs):
    values = {"amount": 20.0, "blur": 4.0, "smooth": 12.0}
    y, x = np.mgrid[0:400, 0:400].astype(np.float32)
    img = np.repeat((0.3 + 0.3 * (np.hypot(x - 200, y - 200) < 120))[..., None], 3, axis=2).astype(np.float32)
    full = run(algs["edge_flow"], [img], 1.0, **values)
    proxy = run(algs["edge_flow"], [fields.resize(img, 100, 100)], 0.25, **values)
    small = fields.resize(full, 100, 100)
    assert np.abs(small - proxy).mean() < 0.3  # proxy pixels, out of a 5 px maximum


# --- Texture -------------------------------------------------------------------------

def test_texture_is_high_where_busy(algs):
    rng = np.random.default_rng(0)
    img = np.full((200, 200, 3), 0.3, np.float32)
    img[:, 100:] += rng.normal(0, 0.1, (200, 100, 1)).astype(np.float32)
    out = run(algs["texture"], [np.clip(img, 0, 1)], detail=2.0, window=8.0)
    assert out[:, :60].max() < 0.02 and out[:, 140:].mean() > 0.5


def test_texture_ignores_transparent_borders(algs):
    rgba = np.zeros((100, 100, 4), np.float32)
    rgba[:, 50:] = [0.3, 0.3, 0.3, 1.0]
    out = run(algs["texture"], [rgba])
    assert out.max() < 0.02


def test_texture_proxy_matches_full_resolution(algs):
    rng = np.random.default_rng(1)
    base = rng.random((50, 50)).astype(np.float32)  # texture with 8 px features at full res
    lum = np.kron(base, np.ones((8, 8), np.float32))
    lum[:, :200] = 0.4
    img = np.repeat(lum[..., None], 3, axis=2)
    values = {"detail": 8.0, "window": 30.0}
    full = run(algs["texture"], [img], 1.0, **values)
    proxy = run(algs["texture"], [fields.resize(img, 100, 100)], 0.25, **values)
    assert abs(float(fields.resize(full, 100, 100)[:, 70:].mean()) - float(proxy[:, 70:].mean())) < 0.1


# --- Skeleton ------------------------------------------------------------------------

def test_skeleton_of_a_bar_is_its_centre_line(algs):
    m = np.zeros((100, 200), np.float32)
    m[40:61, 20:180] = 1
    out = run(algs["skeleton"], [m], smooth=0.0, width=3.0)
    rows = np.flatnonzero(out[:, 100] > 0.5)
    assert len(rows) in (3, 4) and abs(rows.mean() - 50) <= 1
    assert out[:, :15].max() == 0
    assert run(algs["skeleton"], [np.zeros((20, 20), np.float32)]).max() == 0


# --- Segments ------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["slic", "felzenszwalb"])
def test_segments_follow_colour_boundaries(algs, method):
    img = np.full((120, 120, 3), 0.05, np.float32)
    img[:, 45:] = 0.8  # off SLIC's starting grid, so no segment starts on the step
    out = run(algs["segments"], [img], method=method, size=40.0)
    assert out.dtype == np.int32 and out.min() >= 1
    left, right = set(np.unique(out[:, :40])), set(np.unique(out[:, 50:]))
    assert not (left & right)


def test_slic_follows_a_diagonal_boundary(algs):
    # A regular grid (colour ignored) would put many segments across the diagonal.
    y, x = np.mgrid[0:160, 0:160]
    img = np.where((x > y)[..., None], 0.7, 0.1).astype(np.float32) * np.ones(3, np.float32)
    out = run(algs["segments"], [img], size=40.0)
    above, below = set(np.unique(out[x > y + 6])), set(np.unique(out[x < y - 6]))
    assert len(above & below) <= 1


def test_segments_leave_transparent_pixels_out(algs):
    rgba = np.concatenate([step_image(80), np.ones((80, 80, 1), np.float32)], axis=2)
    rgba[:20] = 0
    for method in ("slic", "felzenszwalb"):
        out = run(algs["segments"], [rgba], method=method, size=20.0)
        assert out[:20].max() == 0 and out[25:].min() >= 1


def test_segments_proxy_matches_full_resolution(algs):
    rng = np.random.default_rng(2)
    img = np.kron(rng.random((6, 6, 3)).astype(np.float32), np.ones((100, 100, 1), np.float32))  # 600 px
    full = run(algs["segments"], [img], 1.0, size=100.0)
    proxy = run(algs["segments"], [fields.resize(img, 150, 150)], 0.25, size=100.0)
    assert label_agreement(fields.resize(full, 150, 150), proxy) > 0.9


# --- Voronoi -------------------------------------------------------------------------

def test_voronoi_peaks_split_between_bumps(algs):
    y, x = np.mgrid[0:100, 0:200].astype(np.float32)
    f = np.exp(-((x - 50) ** 2 + (y - 50) ** 2) / 200) + np.exp(-((x - 150) ** 2 + (y - 50) ** 2) / 200)
    out = run(algs["voronoi"], [f.astype(np.float32)], mode="peaks", spacing=20.0, smooth=0.0)
    assert len(np.unique(out)) == 2 and out[50, 90] != out[50, 110] and out[50, 10] == out[50, 90]


def test_voronoi_scatter_is_denser_where_bright(algs):
    f = np.zeros((200, 400), np.float32)
    f[:, 200:] = 1.0
    f[:, :200] = 0.1
    out = run(algs["voronoi"], [f], spacing=20.0, seed=3)
    assert len(np.unique(out[:, 250:])) > 3 * len(np.unique(out[:, :150]))
    assert np.array_equal(out, run(algs["voronoi"], [f], spacing=20.0, seed=3))
    assert run(algs["voronoi"], [np.zeros((20, 20), np.float32)]).max() == 0


def test_voronoi_proxy_matches_full_resolution(algs):
    f = np.full((400, 400), 0.8, np.float32)
    full = run(algs["voronoi"], [f], 1.0, spacing=80.0)
    proxy = run(algs["voronoi"], [fields.resize(f, 100, 100)], 0.25, spacing=80.0)
    assert np.mean(fields.resize(full, 100, 100) == proxy) > 0.9  # the same points, so the same ids


# --- Reaction-Diffusion ----------------------------------------------------------------

def test_reaction_diffusion_confined_to_the_mask(algs):
    m = np.zeros((120, 120), np.float32)
    m[30:90, 30:90] = 1
    out = run(algs["reaction_diffusion"], [m], size=16.0, iterations=1500, confine=True)
    assert out.shape == m.shape and 0 <= out.min() and out.max() <= 1
    assert out[:25].max() < 0.02 and out[40:80, 40:80].std() > 0.1


def test_reaction_diffusion_proxy_matches_full_resolution(algs):
    m = np.ones((240, 240), np.float32)
    values = {"size": 32.0, "iterations": 1500, "pattern": "maze"}
    full = run(algs["reaction_diffusion"], [m], 1.0, **values)
    proxy = run(algs["reaction_diffusion"], [fields.resize(m, 120, 120)], 0.5, **values)
    assert np.abs(fields.resize(full, 120, 120) - proxy).mean() < 0.03  # the same simulation
