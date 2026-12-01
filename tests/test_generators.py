"""Generators: Gradient, Noise and Domain Warp."""

import numpy as np
import pytest

from imgfx import algorithms, fields
from imgfx.pipeline import evaluate


@pytest.fixture(scope="module")
def algs():
    found = {}
    for name in ("gradient", "noise", "domain_warp"):
        a = algorithms.load_file(algorithms.default_algorithms_dir() / f"{name}.py")
        assert isinstance(a, algorithms.Algorithm), getattr(a, "message", a)
        found[name] = a
    return found


def gen(alg, width, height, at=1.0, **values):
    return evaluate(alg, [], values, at, canvas=(width, height))


def test_linear_gradient(algs):
    g = gen(algs["gradient"], 200, 100)
    assert g.shape == (100, 200) and g.dtype == np.float32
    assert g[0, 0] < 0.01 and g[0, -1] > 0.99 and abs(g[50, 100] - 0.5) < 0.01
    assert np.allclose(g[0], g[-1])  # angle 0: constant down each column
    up = gen(algs["gradient"], 100, 100, angle=90.0)
    assert up[0, 50] > up[-1, 50]  # 90° rises towards the top
    inv = gen(algs["gradient"], 200, 100, invert=True)
    assert np.allclose(inv, 1 - g)


def test_radial_gradient_is_round_on_a_wide_canvas(algs):
    g = gen(algs["gradient"], 300, 100, shape="radial", size=0.1)
    assert g[50, 150] < 0.03  # pixel centres are half a pixel from the exact centre
    # 10 px right and 10 px down from the centre are equally far.
    assert abs(g[50, 160] - g[60, 150]) < 1e-3
    assert g[0, 0] == 1.0


def test_repeat_and_mirror(algs):
    rep = gen(algs["gradient"], 400, 10, size=0.25, repeat="repeat")
    mir = gen(algs["gradient"], 400, 10, size=0.25, repeat="mirror")
    assert rep.min() < 0.01 and rep.max() > 0.99 and np.abs(np.diff(rep[0])).max() > 0.5  # sawtooth jumps
    assert np.abs(np.diff(mir[0])).max() < 0.02  # triangle wave is continuous


@pytest.mark.parametrize("values", [
    {"shape": "linear", "angle": 30.0, "repeat": "mirror", "size": 0.3},
    {"shape": "radial", "center_x": 0.3, "falloff": "smooth"},
])
def test_gradient_proxy_matches_full_resolution(algs, values):
    full = gen(algs["gradient"], 800, 600, 1.0, **values)
    proxy = gen(algs["gradient"], 200, 150, 0.25, **values)
    assert np.abs(fields.resize(full, 200, 150) - proxy).mean() < 0.01


def test_noise_range_seed_and_style(algs):
    n = gen(algs["noise"], 256, 256, scale=60.0)
    assert n.shape == (256, 256) and 0 <= n.min() and n.max() <= 1
    assert abs(float(n.mean()) - 0.5) < 0.08 and 0.1 < float(n.std()) < 0.3
    assert np.array_equal(n, gen(algs["noise"], 256, 256, scale=60.0))
    other = gen(algs["noise"], 256, 256, scale=60.0, seed=2)
    assert np.corrcoef(n.ravel(), other.ravel())[0, 1] < 0.3
    for style in ("billow", "ridged"):
        s = gen(algs["noise"], 256, 256, scale=60.0, style=style)
        assert abs(float(s.mean()) - 0.5) < 0.1 and float(s.std()) > 0.08


def test_noise_proxy_matches_full_resolution(algs):
    values = {"scale": 200.0, "octaves": 6}
    full = gen(algs["noise"], 800, 800, 1.0, **values)
    proxy = gen(algs["noise"], 200, 200, 0.25, **values)
    small = fields.resize(full, 200, 200)
    assert np.corrcoef(small.ravel(), proxy.ravel())[0, 1] > 0.97
    assert abs(float(small.std()) - float(proxy.std())) < 0.03


def test_domain_warp_is_a_vector_field_of_the_right_length(algs):
    f = gen(algs["domain_warp"], 1000, 600, scale=10.0, amount=2.0)
    assert f.shape == (600, 1000, 2) and f.dtype == np.float32
    longest = 0.02 * 1000  # Amount is a percentage of the long side
    assert np.allclose(f.std(axis=(0, 1)), 0.4 * longest, rtol=0.15)
    assert 0.9 < float((np.hypot(f[..., 0], f[..., 1]) < longest).mean()) < 0.99
    assert np.array_equal(f, gen(algs["domain_warp"], 1000, 600, scale=10.0, amount=2.0))
    other = gen(algs["domain_warp"], 1000, 600, scale=10.0, amount=2.0, seed=2)
    assert abs(np.corrcoef(f[..., 0].ravel(), other[..., 0].ravel())[0, 1]) < 0.3
    assert not gen(algs["domain_warp"], 100, 100, amount=0.0).any()


def test_domain_warp_iterations_fold_the_field(algs):
    plain = gen(algs["domain_warp"], 600, 600, iterations=0)
    warped = gen(algs["domain_warp"], 600, 600, iterations=3, warp=2.0)
    slope = lambda f: float(np.abs(np.diff(f, axis=1)).mean())  # noqa: E731
    assert slope(warped) > 2 * slope(plain)


@pytest.mark.parametrize("values", [{"iterations": 0}, {}])
def test_domain_warp_proxy_matches_full_resolution(algs, values):
    full = gen(algs["domain_warp"], 2000, 1500, 1.0, **values)
    proxy = gen(algs["domain_warp"], 500, 375, 0.25, **values)
    small = fields.resize(full, 500, 375)  # also scales the vectors by 0.25
    assert np.abs(small - proxy).mean() < 0.05 * np.abs(proxy).mean()


def test_domain_warp_grid_does_not_depend_on_rounding(algs):
    """At half of 8073 × 5382 the old grid got one more row than at full size (80.01
    rounded up), and with 3 Iterations that reshuffled the whole field."""
    values = dict(amount=2.85, scale=10.0, octaves=1, iterations=3, warp=1.35)
    full = gen(algs["domain_warp"], 8073, 5382, 1.0, **values)
    half = gen(algs["domain_warp"], 4036, 2691, 0.5, **values)
    small = fields.resize(full, 4036, 2691)
    assert np.abs(small - half).mean() < 0.02 * np.abs(half).mean()
