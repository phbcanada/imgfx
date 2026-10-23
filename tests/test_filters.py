"""Shared filters: weighted_gaussian, structure_tensor and orientation."""

import numpy as np

from imgfx.filters import orientation, structure_tensor, threshold_edges, weighted_gaussian


def test_weighted_gaussian_ignores_zero_weight_pixels():
    x = np.zeros((50, 50), np.float32)
    x[:, 25:] = 1.0
    w = np.zeros((50, 50), np.float32)
    w[:, 25:] = 1.0
    out = weighted_gaussian(x, w, 4.0)
    assert np.allclose(out[:, 25:], 1.0, atol=1e-5)  # the zeros on the left don't leak in
    assert np.allclose(weighted_gaussian(x, None, 4.0)[:, 24:26].mean(axis=1), 0.5, atol=1e-3)
    rgb = np.repeat(x[..., None], 3, axis=2)
    assert np.allclose(weighted_gaussian(rgb, w, 4.0)[..., 1], out)


def test_orientation_of_a_vertical_edge():
    plane = np.zeros((60, 60), np.float32)
    plane[:, 30:] = 1.0
    angle, coherence, energy = orientation(*structure_tensor(plane, 1.0, 3.0))
    assert abs(angle[30, 30]) < 1e-3  # the gradient points along x
    assert coherence[30, 30] > 0.99 and energy[30, 30] > 0.1 and energy[30, 5] < 1e-6
    diag = np.fromfunction(lambda y, x: (x + y > 60).astype(np.float32), (60, 60))
    a, c, _ = orientation(*structure_tensor(diag, 1.0, 3.0))
    assert abs(a[30, 30] - np.pi / 4) < 0.05 and c[30, 30] > 0.95


def test_threshold_edges_keeps_strong_edges_at_their_strength():
    e = np.linspace(0, 1, 101, dtype=np.float32)
    out = threshold_edges(e, 0.5)
    assert np.all(out[e <= 0.4] == 0)            # below 0.8 x threshold: removed
    assert np.allclose(out[e >= 0.5], e[e >= 0.5])  # accepted edges unchanged
    assert np.all(np.diff(out) >= 0)            # no reversal in the fade
    assert threshold_edges(e, 0.0) is e
