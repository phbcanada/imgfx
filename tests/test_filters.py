"""Shared filters: weighted_gaussian, structure_tensor, orientation and the label measures."""

import numpy as np
import pytest

from imgfx.color import oklab_to_rgb
from imgfx.filters import (edge_strength, label_geometry, label_means, orientation, structure_tensor, threshold_edges,
                           weighted_gaussian)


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


def test_label_geometry_gives_area_and_centroid_per_id():
    ids = np.zeros((1100, 8), np.int32)  # taller than one strip of rows
    ids[600:, 4:] = 2
    ids[:4, :2] = 1
    area, cx, cy = label_geometry(ids)
    np.testing.assert_allclose(area, [ids.size - 2008, 8, 2000])
    np.testing.assert_allclose([cx[1], cy[1], cx[2], cy[2]], [0.5, 1.5, 5.5, 849.5])


def test_label_means_are_weighted_and_empty_ids_are_zero():
    ids = np.array([[1, 1, 3, 3]], np.int32)
    values = np.array([[[1, 0], [3, 0], [5, 2], [7, 4]]], np.float32)
    np.testing.assert_allclose(label_means(values, ids), [[0, 0], [2, 0], [0, 0], [6, 3]])
    weight = np.array([[1, 3, 0, 0]], np.float32)
    np.testing.assert_allclose(label_means(values[..., 0], ids, weight), [0, 2.5, 0, 0])


@pytest.mark.parametrize("blur", [0.5, 0.8, 1.5, 3.0, 8.0])
@pytest.mark.parametrize("phase", [0.0, 0.3])
def test_edge_strength_reads_a_step_as_its_height_at_every_blur(blur, phase):
    # An area-sampled black-to-white step (as a downsampled edge looks); proxies use small
    # blurs, full renders large ones, so the reading must not depend on the blur.
    x = np.arange(200, dtype=np.float32) - 100 - phase
    row = np.clip(x + 0.5, 0, 1)
    lab = np.zeros((40, 200, 3), np.float32)
    lab[..., 0] = row  # OKLab lightness 0 to 1
    rgb = np.maximum(oklab_to_rgb(lab), 0)
    peak = edge_strength(rgb, None, blur, 0.1).max() / 0.1
    assert 0.9 < peak < 1.05
