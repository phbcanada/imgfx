"""The milestone 4 example algorithms: Edges, Distance, Gradient Field, Displace, Mask Merge."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("edges", "edge_colors", "distance", "gradient_field", "displace", "mask_merge"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def run(alg, inputs, scale=1.0, **values):
    return evaluate(alg, inputs, values, scale)


def disc_image(size=400, radius=0.3):
    """Linear rgb: a light disc on a dark background, soft edge of ~2 px."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    r = np.hypot(x - size / 2, y - size / 2) / size
    t = np.clip((radius - r) * size / 2 + 0.5, 0, 1)
    return np.repeat((0.02 + 0.6 * t)[..., None], 3, axis=2).astype(np.float32)


def test_edges_flat_is_zero_and_a_full_step_reaches_one(algs):
    flat = np.full((50, 50, 3), 0.3, np.float32)
    assert run(algs["edges"], [flat]).max() < 1e-4
    step = np.zeros((50, 50, 3), np.float32)
    step[:, 25:] = 1.0
    out = run(algs["edges"], [step], blur=3.0, strength=1.0)
    assert 0.85 < out.max() <= 1.0 and out[:, :5].max() < 1e-3


def test_edges_ignore_transparent_pixels(algs):
    img = np.zeros((40, 40, 4), np.float32)
    img[:, 20:] = (0.5, 0.5, 0.5, 1.0)
    assert run(algs["edges"], [img])[:, :15].max() < 1e-3


def test_edge_colors_are_the_image_premultiplied_by_edge_strength(algs):
    img = np.zeros((40, 40, 4), np.float32)
    img[:, 20:] = (0.6, 0.3, 0.1, 1.0)
    img[:, 30:] *= 0.5  # half transparent: same straight colour
    out = run(algs["edge_colors"], [img], blur=1.5)
    edges = run(algs["edges"], [img], blur=1.5)
    assert out.shape == (40, 40, 4)
    np.testing.assert_allclose(out[..., 3], edges, atol=1e-6)
    lit = out[..., 3] > 0.05
    straight = out[..., :3][lit] / out[..., 3][lit][:, None]
    np.testing.assert_allclose(straight, np.broadcast_to([0.6, 0.3, 0.1], straight.shape), atol=1e-5)
    assert out[:, 5:15].max() < 1e-3  # flat and transparent: nothing


def test_distance_rises_to_one_at_range(algs):
    mask = np.zeros((101, 101), np.float32)
    mask[50, 50] = 1
    out = run(algs["distance"], [mask], range=40.0)
    assert out[50, 50] == 0
    assert out[50, 70] == pytest.approx(0.5, abs=1e-3) and out[50, 90] == pytest.approx(1.0)
    inside = run(algs["distance"], [1 - mask], range=40.0, measure="inside")
    np.testing.assert_allclose(inside, out)


def test_distance_of_an_empty_mask_is_far_everywhere(algs):
    assert run(algs["distance"], [np.zeros((5, 5), np.float32)]).min() == 1


def test_gradient_field_on_a_ramp(algs):
    ramp = np.tile(np.linspace(0, 1, 64, dtype=np.float32), (32, 1))
    up = run(algs["gradient_field"], [ramp], amount=100 * 10 / 64, smooth=0.0)  # 10 px
    np.testing.assert_allclose(up[5:-5, 5:-5, 0], 10.0, rtol=1e-3)
    np.testing.assert_allclose(up[5:-5, 5:-5, 1], 0.0, atol=1e-4)
    along = run(algs["gradient_field"], [ramp], amount=100 * 10 / 64, smooth=0.0, direction="along")
    np.testing.assert_allclose(along[5:-5, 5:-5, 1], -10.0, rtol=1e-3)
    flat = run(algs["gradient_field"], [np.zeros((8, 8), np.float32)])
    assert not flat.any()


def test_displace_moves_content_along_the_field(algs):
    img = np.zeros((20, 30, 4), np.float32)
    img[10, 10] = 1
    field = np.zeros((20, 30, 2), np.float32)
    field[..., 0] = 3
    out = run(algs["displace"], [img, field])
    assert out[10, 13, 0] == pytest.approx(1) and out[10, 10, 0] == 0
    np.testing.assert_allclose(run(algs["displace"], [img, field], amount=0.0), img)


def test_mask_merge_blends_and_composites(algs):
    base = np.full((10, 10, 4), 0.5, np.float32)
    base[..., 3] = 1
    other = np.zeros((10, 10, 4), np.float32)
    other[:, :5] = (0.8, 0, 0, 0.8)  # left half: 80 % opaque red; right half: transparent
    mask = np.ones((10, 10), np.float32)
    out = run(algs["mask_merge"], [base, other, mask])
    np.testing.assert_allclose(out[0, 0], [0.5 * 0.2 + 0.8, 0.1, 0.1, 1.0], rtol=1e-5)
    np.testing.assert_allclose(out[0, 9], base[0, 9])  # transparent other: base shows
    off = run(algs["mask_merge"], [base, other, mask], invert=True)
    np.testing.assert_allclose(off, base)


def test_mask_merge_fits_another_size_and_keeps_rgb(algs):
    base = np.zeros((10, 20, 3), np.float32)
    other = np.ones((40, 40, 3), np.float32)
    out = run(algs["mask_merge"], [base, other, np.full((10, 20), 0.5, np.float32)], align="fit")
    assert out.shape == (10, 20, 3)
    assert out[5, 0, 0] == 0 and out[5, 10, 0] == pytest.approx(0.5, abs=0.02)


def test_the_slice_looks_the_same_at_proxy_and_full_resolution(algs):
    """Edges -> Distance -> Gradient Field -> Displace at full size and at half size
    (spatial parameters scaled) agree after shrinking the full result."""
    full = disc_image(400)
    half = fields.resize(full, 200, 200)
    params = {"edges": {"blur": 4.0}, "distance": {"range": 60.0, "threshold": 0.3},
              "gradient_field": {"amount": 5.0, "smooth": 4.0}, "displace": {}}

    def chain(img, scale):
        e = run(algs["edges"], [img], scale, **params["edges"])
        d = run(algs["distance"], [e], scale, **params["distance"])
        g = run(algs["gradient_field"], [d], scale, **params["gradient_field"])
        return e, d, g, run(algs["displace"], [img, g], scale)

    for name, a, b in zip(["edges", "distance", "gradient", "displace"], chain(full, 1.0), chain(half, 0.5)):
        shrunk = fields.resize(a, 200, 200)
        # Displace's worst pixels are on the disc's sharp rim, where a sub-pixel shift is a big step.
        tolerance = {"edges": 0.06, "distance": 0.03, "gradient": 1.5, "displace": 0.045}[name]
        assert np.abs(shrunk - b).mean() < tolerance / 4, name
        assert np.percentile(np.abs(shrunk - b), 99) < tolerance * 3, name


def test_mask_merge_fits_a_base_of_another_size(algs):
    base = np.ones((40, 40, 3), np.float32)
    other = np.zeros((10, 20, 3), np.float32)
    mask = np.zeros((10, 20), np.float32)
    out = evaluate(algs["mask_merge"], [base, other, mask], {}, 1.0, canvas=(20, 10))
    assert out.shape == (10, 20, 3) and out.min() == pytest.approx(1)


def test_edge_threshold_removes_weak_edges(algs):
    data = pytest.importorskip("skimage.data")
    from imgfx.color import srgb_to_linear
    img = srgb_to_linear(data.coffee().astype(np.float32) / 255)
    counts = [int((run(algs["edges"], [img], threshold=t) > 0.05).sum()) for t in (0.0, 0.3, 0.6)]
    assert counts[0] > counts[1] > counts[2] > 0
    plain = run(algs["edges"], [img])
    kept = run(algs["edges"], [img], threshold=0.3)
    strong = plain >= 0.3
    assert np.allclose(kept[strong], plain[strong])
    colors = run(algs["edge_colors"], [img], threshold=0.3)
    np.testing.assert_allclose(colors[..., 3], kept, atol=1e-6)
