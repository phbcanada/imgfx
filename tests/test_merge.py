"""Seamless Merge (multiband blending through a mask), Detail Transfer and Detail Transfer 2."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.color import rgb_to_oklab
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("seamless_merge", "mask_merge", "detail_transfer", "detail_transfer_2"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def run(alg, inputs, scale=1.0, **values):
    return evaluate(alg, inputs, values, scale)


def flat(h, w, v, channels=3):
    return np.full((h, w, channels), v, np.float32)


def right_half(h, w):
    m = np.zeros((h, w), np.float32)
    m[:, w // 2:] = 1
    return m


def test_seamless_merge_is_exact_where_the_mask_is_0_or_1(algs):
    rng = np.random.default_rng(0)
    base = rng.random((50, 70, 4)).astype(np.float32)
    other = rng.random((50, 70, 3)).astype(np.float32)
    np.testing.assert_allclose(run(algs["seamless_merge"], [base, other, np.zeros((50, 70), np.float32)]), base)
    out = run(algs["seamless_merge"], [base, other, np.ones((50, 70), np.float32)])
    np.testing.assert_allclose(out[..., :3], other, atol=1e-5)
    np.testing.assert_allclose(out[..., 3], 1, atol=1e-6)
    inverted = run(algs["seamless_merge"], [base, other, np.ones((50, 70), np.float32)], invert=True)
    np.testing.assert_allclose(inverted, base)


def test_seamless_merge_eases_broad_differences_over_max_blend(algs):
    base, other, mask = flat(20, 400, 0.2), flat(20, 400, 0.6), right_half(20, 400)
    wide = run(algs["seamless_merge"], [base, other, mask], max_blend=64.0)[10, :, 0]
    assert wide[100] == pytest.approx(0.2, abs=0.01) and wide[300] == pytest.approx(0.6, abs=0.01)
    assert 0.25 < wide[190] < 0.4 and 0.4 < wide[210] < 0.55  # a gradual transition
    hard = run(algs["seamless_merge"], [base, other, mask], max_blend=1.0)[10, :, 0]
    assert hard[197] == pytest.approx(0.2, abs=0.02) and hard[203] == pytest.approx(0.6, abs=0.02)


def test_seamless_merge_keeps_fine_detail_crisp_at_the_seam(algs):
    base = flat(20, 400, 0.5)
    other = flat(20, 400, 0.5)
    other[:, ::2] = 0.9  # fine stripes
    mask = right_half(20, 400)
    out = run(algs["seamless_merge"], [base, other, mask], max_blend=64.0)[10, :, 0]
    feathered = run(algs["mask_merge"], [base, other, mask], softness=16.0)[10, :, 0]
    def stripes(row, x):
        return abs(row[x] - row[x + 1])

    # Just inside the mask: (nearly) full stripes; just outside: none. A feather fades
    # them in over its whole width, ghosting them into the base.
    assert stripes(out, 204) > 0.35 and stripes(out, 194) < 0.05
    assert stripes(feathered, 204) < 0.3 and stripes(feathered, 194) > 0.1
    assert np.abs(np.diff(out[:190])).max() < 0.01  # no stripes leak into the base


def test_seamless_merge_lets_the_base_show_through_transparency(algs):
    base = flat(30, 30, 0.3)
    other = np.zeros((30, 30, 4), np.float32)
    other[:, :15] = (0.8, 0.8, 0.8, 1)
    out = run(algs["seamless_merge"], [base, other, np.ones((30, 30), np.float32)])
    np.testing.assert_allclose(out[:, 20:], 0.3, atol=1e-5)
    np.testing.assert_allclose(out[:, :10], 0.8, atol=1e-5)


def test_seamless_merge_looks_the_same_at_proxy_and_full_resolution(algs):
    y, x = np.mgrid[0:400, 0:400].astype(np.float32)
    base = np.stack([0.3 + 0.2 * np.sin(x / 15), 0.4 + 0 * x, 0.5 + 0.2 * np.cos(y / 20)], axis=-1).astype(np.float32)
    other = np.stack([0.7 + 0 * x, 0.2 + 0.1 * np.sin(y / 9), 0.1 + 0 * x], axis=-1).astype(np.float32)
    mask = ((x - 200) ** 2 + (y - 200) ** 2 < 120 ** 2).astype(np.float32)
    values = {"max_blend": 80.0}
    full = run(algs["seamless_merge"], [base, other, mask], **values)
    small = [fields.resize(a, 100, 100) for a in (base, other, mask)]
    proxy = run(algs["seamless_merge"], small, 0.25, **values)
    diff = np.abs(fields.resize(full, 100, 100) - proxy)
    assert diff.mean() < 0.01 and np.percentile(diff, 99) < 0.05


def oklab_l(img):
    rgb = img[..., :3] / img[..., 3:] if img.shape[2] == 4 else img
    return rgb_to_oklab(np.maximum(rgb, 0))[..., 0]


def stripes(h, w, period, low=0.1, high=0.4):
    x = np.arange(w)
    v = np.where((x // (period // 2)) % 2 == 0, low, high).astype(np.float32)
    return np.broadcast_to(v[None, :, None], (h, w, 3)).copy()


def warm_ramp(h, w):
    t = np.linspace(0.1, 0.8, w, dtype=np.float32)[None, :].repeat(h, 0)
    return np.dstack([t, 0.6 * t, 0.3 * t])


@pytest.mark.parametrize("smoothing", ["edge-aware", "blur"])
def test_detail_transfer_of_an_image_onto_itself_changes_nothing(algs, smoothing):
    img = np.random.default_rng(1).random((80, 90, 3)).astype(np.float32) * 0.8 + 0.05
    out = run(algs["detail_transfer"], [img, img], smoothing=smoothing)  # replace own detail with own detail
    np.testing.assert_allclose(out, img, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(run(algs["detail_transfer"], [img, stripes(80, 90, 8)], mode="add", amount=0.0), img)


@pytest.mark.parametrize("smoothing", ["edge-aware", "blur"])
def test_detail_transfer_puts_texture_on_the_base_and_keeps_its_colour(algs, smoothing):
    base = warm_ramp(100, 200)
    out = run(algs["detail_transfer"], [base, stripes(100, 200, 6)], smoothing=smoothing, edges=0.5)
    lightness_step = np.abs(np.diff(oklab_l(out), axis=1)).mean()
    assert lightness_step > 5 * np.abs(np.diff(oklab_l(base), axis=1)).mean()
    # Colour is scaled as a whole: the channels keep their ratios.
    np.testing.assert_allclose(out[..., 1] / out[..., 0], 0.6, rtol=1e-4)
    np.testing.assert_allclose(out[..., 2] / out[..., 0], 0.3, rtol=1e-4)
    # The broad light is the base's: averaged over a stripe period, lightness follows it.
    k = np.ones(6) / 6
    smooth_out = np.convolve(oklab_l(out)[50], k, "valid")
    smooth_base = np.convolve(oklab_l(base)[50], k, "valid")
    assert np.abs(smooth_out - smooth_base)[10:-10].mean() < 0.03


def test_detail_transfer_keeps_alpha_and_ignores_transparent_detail(algs):
    base = np.concatenate([warm_ramp(60, 60), np.full((60, 60, 1), 0.5, np.float32)], axis=2)
    base[..., :3] *= base[..., 3:]
    detail = np.concatenate([stripes(60, 60, 6), np.zeros((60, 60, 1), np.float32)], axis=2)
    out = run(algs["detail_transfer"], [base, detail], mode="add")
    np.testing.assert_array_equal(out[..., 3], base[..., 3])
    np.testing.assert_allclose(out, base, rtol=1e-5)  # fully transparent detail adds nothing


@pytest.mark.parametrize("smoothing", ["edge-aware", "blur"])
def test_detail_transfer_looks_the_same_at_proxy_and_full_resolution(algs, smoothing):
    base, detail = warm_ramp(400, 400), stripes(400, 400, 40)
    values = {"radius": 4.0, "smoothing": smoothing}
    full = run(algs["detail_transfer"], [base, detail], **values)
    proxy = run(algs["detail_transfer"], [fields.resize(base, 100, 100), fields.resize(detail, 100, 100)], 0.25,
                **values)
    assert np.abs(oklab_l(fields.resize(full, 100, 100)) - oklab_l(proxy)).mean() < 0.02


# Detail Transfer 2

def step_with_stripes(h, w, period):
    """Fine stripes (contrast 0.1) over a large step from dark to light halfway across."""
    img = stripes(h, w, period, 0.0, 0.1)
    img[:, w // 2:] += 0.5
    return img + 0.1


@pytest.mark.parametrize("keep", [0.0, 0.7])
def test_detail_transfer_2_of_an_image_onto_itself_changes_nothing(algs, keep):
    img = np.random.default_rng(1).random((80, 90, 3)).astype(np.float32) * 0.8 + 0.05
    out = run(algs["detail_transfer_2"], [img, img], keep_outlines=keep, size=(0.5, 5.0))
    np.testing.assert_allclose(out, img, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(run(algs["detail_transfer_2"], [img, stripes(80, 90, 8)], mode="add", amount=0.0), img)


def test_detail_transfer_2_size_selects_the_band(algs):
    x = np.arange(400, dtype=np.float32)
    wave = 0.4 + 0.15 * np.sin(2 * np.pi * x / 20)  # smooth stripes, period 5 % of the long side
    base, detail = warm_ramp(200, 400), np.broadcast_to(wave[None, :, None], (200, 400, 3)).copy()

    def strength(size):
        out = run(algs["detail_transfer_2"], [base, detail], size=size, view="detail")
        return (oklab_l(out) - 0.5)[:, 50:-50].std()  # detail view: lightness 0.5 + detail

    assert strength((0.0, 4.0)) > 0.05           # the band covers the stripes
    assert strength((0.0, 0.2)) < 0.1 * strength((0.0, 4.0))  # below their size
    assert strength((8.0, 10.0)) < 0.1 * strength((0.0, 4.0))  # above their size


def test_detail_transfer_2_keeps_texture_and_drops_outlines(algs):
    detail = step_with_stripes(200, 400, 8)
    base = flat(200, 400, 0.3)
    values = dict(size=(0.0, 2.0), view="detail", keep_outlines=1.0, outline_contrast=0.2)
    d = oklab_l(run(algs["detail_transfer_2"], [base, detail], **values)) - 0.5
    plain = oklab_l(run(algs["detail_transfer_2"], [base, detail], **{**values, "keep_outlines": 0.0})) - 0.5
    near, far = slice(190, 210), slice(20, 120)
    assert np.abs(plain[:, near]).max() > 0.15         # without it, the step's halo comes through
    assert np.abs(d[:, near]).max() < 0.03             # with it, the outline is gone
    np.testing.assert_allclose(d[:, far], plain[:, far], atol=1e-3)  # the fine stripes are untouched
    where = run(algs["detail_transfer_2"], [base, detail], **{**values, "view": "where"})
    assert where[:, near, 0].max() < 0.05 and where[:, far, 0].min() > 0.99


def test_detail_transfer_2_keeps_alpha_and_colour(algs):
    base = np.concatenate([warm_ramp(60, 60), np.full((60, 60, 1), 0.5, np.float32)], axis=2)
    base[..., :3] *= base[..., 3:]
    out = run(algs["detail_transfer_2"], [base, stripes(60, 60, 6)], mode="add", size=(0.0, 10.0))
    np.testing.assert_array_equal(out[..., 3], base[..., 3])
    np.testing.assert_allclose(out[..., 1] / out[..., 0], 0.6, rtol=1e-4)
    transparent = np.concatenate([stripes(60, 60, 6), np.zeros((60, 60, 1), np.float32)], axis=2)
    np.testing.assert_allclose(run(algs["detail_transfer_2"], [base, transparent], mode="add"), base, rtol=1e-5)
    for view in ("detail", "where"):
        assert run(algs["detail_transfer_2"], [base, stripes(60, 60, 6)], view=view).shape == base.shape


@pytest.mark.parametrize("keep", [0.0, 1.0])
def test_detail_transfer_2_looks_the_same_at_proxy_and_full_resolution(algs, keep):
    base, detail = warm_ramp(400, 400), step_with_stripes(400, 400, 40)
    values = {"size": (0.5, 4.0), "keep_outlines": keep}
    full = run(algs["detail_transfer_2"], [base, detail], **values)
    proxy = run(algs["detail_transfer_2"], [fields.resize(base, 100, 100), fields.resize(detail, 100, 100)], 0.25,
                **values)
    assert np.abs(oklab_l(fields.resize(full, 100, 100)) - oklab_l(proxy)).mean() < 0.02
