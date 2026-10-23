"""Seamless Merge (multiband blending through a mask)."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("seamless_merge", "mask_merge"):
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
