"""Milestone 5 classic extractors: Range Mask, Edge Flow, Texture, Skeleton, Segments,
Voronoi, Reaction-Diffusion."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.color import oklab_to_rgb
from imgfx.pipeline import evaluate

NAMES = ("range_mask", "edge_flow", "field_mask", "edges", "distance", "texture", "skeleton", "segments", "voronoi", "reaction_diffusion")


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
    out = run(algs["range_mask"], [img], lightness=[0.4, 0.6], lightness_soft=0.05)
    assert out[:, :8].max() < 1e-3 and out[:, 8:16].min() > 0.99 and out[:, 16:].max() < 1e-3


def test_range_mask_selects_hue_and_leaves_out_greys(algs):
    red, blue, grey = oklch(0.6, 0.15, 30), oklch(0.6, 0.15, 265), oklch(0.6, 0.0, 0)
    img = np.concatenate([red, blue, grey], axis=1)
    out = run(algs["range_mask"], [img], hue=30.0, hue_width=40.0, hue_soft=10.0)
    assert out[:, :8].min() > 0.99 and out[:, 8:16].max() < 1e-3 and out[:, 16:].max() < 1e-3
    wrap = run(algs["range_mask"], [oklch(0.6, 0.15, 355)], hue=10.0, hue_width=40.0)
    assert wrap.min() > 0.99  # hue distance wraps around 360°


def test_range_mask_greys_can_match_any_hue(algs):
    red, blue, grey = oklch(0.6, 0.15, 30), oklch(0.6, 0.15, 265), oklch(0.6, 0.0, 0)
    img = np.concatenate([red, blue, grey], axis=1)
    out = run(algs["range_mask"], [img], hue=30.0, hue_width=40.0, hue_soft=10.0, greys_any_hue=True)
    assert out[:, :8].min() > 0.99 and out[:, 8:16].max() < 1e-3 and out[:, 16:].min() > 0.99
    # The Saturation range still leaves them out.
    out = run(algs["range_mask"], [img], hue=30.0, hue_width=40.0, saturation=[20.0, 100.0],
              saturation_soft=0.0, greys_any_hue=True)
    assert out[:, 16:].max() < 1e-3


def test_range_mask_saturation_alpha_and_invert(algs):
    vivid = oklch(0.6, 0.2, 140)
    rgba = np.concatenate([vivid, np.ones((8, 8, 1), np.float32)], axis=2)
    rgba[:, :4] = 0  # transparent left half
    out = run(algs["range_mask"], [rgba], saturation=[60.0, 100.0])
    assert out[:, 4:].min() > 0.99 and out[:, :4].max() == 0
    assert run(algs["range_mask"], [vivid], saturation=[0.0, 30.0], saturation_soft=5.0, invert=True).min() > 0.99


def test_range_mask_saturation_is_relative_to_the_gamut_at_that_lightness(algs):
    # A dark red on the gamut edge has little chroma but full saturation; a pale pink of
    # more chroma is less saturated than it.
    dark_red = np.zeros((8, 8, 3), np.float32)
    dark_red[..., 0] = 0.05
    pink = np.broadcast_to(np.array([0.9, 0.5, 0.5], np.float32), (8, 8, 3)).copy()
    img = np.concatenate([dark_red, pink], axis=1)
    out = run(algs["range_mask"], [img], saturation=[90.0, 100.0], saturation_soft=0.0)
    assert out[:, :8].min() == 1 and out[:, 8:].max() == 0


def _pick(alg, rgb, values=None, extend=False):
    from imgfx.pipeline import apply_pick
    return apply_pick(alg, tuple(np.float32(rgb)), values or alg.defaults(), extend)


def test_range_mask_pick_selects_the_colour_and_its_neighbours(algs):
    alg = algs["range_mask"]
    teal = oklch(0.6, 0.1, 190)
    v = _pick(alg, teal[0, 0])
    assert v["hue_width"] == 30 and abs(v["hue"] - 190) <= 1
    assert v["lightness"][0] <= 0.5 and v["lightness"][1] >= 0.7
    assert run(alg, [teal], **v).min() > 0.99
    assert run(alg, [oklch(0.6, 0.1, 280)], **v).max() < 1e-3      # another hue
    assert run(alg, [oklch(0.2, 0.05, 190)], **v).max() < 1e-3     # much darker


def test_range_mask_pick_of_a_grey_accepts_every_hue(algs):
    v = _pick(algs["range_mask"], oklch(0.5, 0.0, 0)[0, 0])
    assert v["hue_width"] == 360 and v["saturation"][0] == 0


def test_range_mask_shift_pick_extends_across_0_degrees(algs):
    alg = algs["range_mask"]
    v = _pick(alg, oklch(0.6, 0.12, 350)[0, 0])
    v = _pick(alg, oklch(0.7, 0.12, 20)[0, 0], v, extend=True)
    # The shorter way round: 335..35 (60°), not the long way through green and blue.
    assert v["hue_width"] <= 62 and (v["hue"] >= 359 or v["hue"] <= 6)
    for h in (350, 0, 20):
        assert run(alg, [oklch(0.65, 0.12, h)], **v).min() > 0.99
    assert v["lightness"][1] >= 0.79                                 # took in the lighter colour too
    grey = _pick(alg, oklch(0.5, 0.0, 0)[0, 0], v, extend=True)
    assert grey["hue"] == v["hue"] and grey["hue_width"] == v["hue_width"]  # a grey leaves hue alone


def test_range_mask_loads_old_lightness_and_chroma_values(algs):
    from imgfx.graph import Pipeline

    p = Pipeline.from_json({"format": "imgfx-pipeline", "version": 2, "stages": [{"id": 1, "kind": "file", "path": None},
                                       {"id": 2, "kind": "algorithm", "algorithm": "range_mask", "inputs": [1],
                                        "values": {"lightness_min": 0.3, "lightness_max": 0.8, "lightness_soft": 0.1,
                                                   "chroma_min": 0.05, "chroma_max": 0.4, "chroma_soft": 0.02}}]})
    notes = p.update_algorithms({"range_mask": algs["range_mask"]})
    values = p.stages[1].values
    assert values["lightness"] == (0.3, 0.8) and values["saturation"] == (0.0, 100.0)
    assert any("became the range lightness" in n for n in notes)
    assert any("'chroma_min' dropped" in n for n in notes)
    assert not any("lightness_min" in n and "dropped" in n for n in notes)


# --- Edge Flow -----------------------------------------------------------------------

def test_edge_flow_runs_along_edges(algs):
    out = run(algs["edge_flow"], [step_image()], amount=5.0)
    at_edge = out[60:140, 100]
    assert np.abs(at_edge[:, 0]).max() < 0.5 and at_edge[:, 1].min() > 5  # vertical edge: points down
    assert np.abs(out[:, :50]).max() < 0.1  # flat: no flow
    across = run(algs["edge_flow"], [step_image()], amount=5.0, direction="across")
    assert across[100, 100, 0] > 5 and abs(across[100, 100, 1]) < 0.5
    horiz = run(algs["edge_flow"], [step_image(vertical=False)], amount=5.0)
    assert horiz[100, 100, 0] > 5  # horizontal edge: points right


def test_edge_flow_proxy_matches_full_resolution(algs):
    values = {"amount": 5.0, "blur": 4.0, "smooth": 12.0}
    y, x = np.mgrid[0:400, 0:400].astype(np.float32)
    img = np.repeat((0.3 + 0.3 * (np.hypot(x - 200, y - 200) < 120))[..., None], 3, axis=2).astype(np.float32)
    full = run(algs["edge_flow"], [img], 1.0, **values)
    proxy = run(algs["edge_flow"], [fields.resize(img, 100, 100)], 0.25, **values)
    small = fields.resize(full, 100, 100)
    assert np.abs(small - proxy).mean() < 0.3  # proxy pixels, out of a 5 px maximum


def disc_mask(size=201, radius=60):
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    return np.clip(radius - np.hypot(x - size // 2, y - size // 2) + 0.5, 0, 1).astype(np.float32)


def test_edge_flow_follows_a_scalar_s_contours(algs):
    out = run(algs["edge_flow"], [disc_mask()], amount=5.0)
    assert out.shape == (201, 201, 2)
    right, top = out[100, 160], out[40, 100]  # on the outline, right of and above the centre
    assert np.hypot(*right) > 5 and abs(right[0]) < 0.1 * abs(right[1])  # vertical there: runs up or down
    assert np.hypot(*top) > 5 and abs(top[1]) < 0.1 * abs(top[0])  # horizontal at the top
    assert np.abs(out[100, 100]).max() < 1e-3 and np.abs(out[0, 0]).max() < 1e-3  # flat inside and out


def test_edge_flow_along_the_distance_of_a_mask_fills_the_space(algs):
    dist = run(algs["distance"], [disc_mask()], range=80.0)
    out = run(algs["edge_flow"], [dist], amount=5.0, strength=20.0)
    beyond = out[100, 185]  # 25 px outside the outline: still flows around it
    assert np.hypot(*beyond) > 3 and abs(beyond[0]) < 0.1 * abs(beyond[1])


def test_edge_flow_threshold_drops_weak_edges(algs):
    img = step_image()
    weak = img.copy()
    weak[:, 150:] *= 1.2  # a faint second edge
    plain = run(algs["edge_flow"], [weak], amount=5.0)
    kept = run(algs["edge_flow"], [weak], amount=5.0, threshold=0.5)
    assert np.hypot(*plain[100, 150]) > 0.5 and np.hypot(*kept[100, 150]) < 0.05
    np.testing.assert_allclose(kept[100, 100], plain[100, 100], rtol=1e-4)  # the strong edge stays


# --- Field Mask ----------------------------------------------------------------------

def test_field_mask_turns_scales_and_masks(algs):
    field = np.zeros((10, 20, 2), np.float32)
    field[..., 0] = 4  # right
    mask = np.zeros((10, 20), np.float32)
    mask[:, 10:] = 0.5
    out = run(algs["field_mask"], [field, mask])
    assert np.abs(out[:, :10]).max() == 0
    np.testing.assert_allclose(out[:, 10:], np.broadcast_to([2, 0], (10, 10, 2)))
    turned = run(algs["field_mask"], [field, mask], rotate=90.0, amount=-2.0, invert=True)
    np.testing.assert_allclose(turned[0, 0], [0, 8], atol=1e-5)  # up (counter-clockwise), reversed: down
    np.testing.assert_allclose(turned[0, 15], [0, 4], atol=1e-5)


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
