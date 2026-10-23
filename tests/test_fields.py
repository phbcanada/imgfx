import numpy as np
import pytest

from imgfx import align, fields


@pytest.mark.parametrize("arr, kind", [
    (np.zeros((2, 3, 3), np.float32), "rgb"),
    (np.zeros((2, 3, 4), np.float32), "rgba"),
    (np.zeros((2, 3), np.float32), "scalar"),
    (np.zeros((2, 3, 2), np.float32), "vector"),
    (np.zeros((2, 3), np.int32), "labels"),
])
def test_data_type(arr, kind):
    assert fields.data_type(arr) == kind


def test_data_type_describes_anything_else():
    assert "(2, 3, 5)" in fields.data_type(np.zeros((2, 3, 5), np.float32))
    assert fields.data_type([1, 2]) == "list"


def test_accepts():
    assert fields.accepts("image", "rgba") and not fields.accepts("image", "scalar")
    assert fields.accepts("any", "labels") and fields.accepts("vector", "vector")
    assert not fields.accepts("scalar", "vector")


def test_resizing_a_vector_field_scales_its_offsets():
    v = np.empty((40, 80, 2), np.float32)
    v[..., 0], v[..., 1] = 3.0, -2.0
    small = fields.resize(v, 20, 20)  # x shrinks 4×, y shrinks 2×
    np.testing.assert_allclose(small[..., 0], 0.75, rtol=1e-4)
    np.testing.assert_allclose(small[..., 1], -1.0, rtol=1e-4)
    big = fields.resize(small, 80, 40)
    np.testing.assert_allclose(big, v, rtol=1e-4)


def test_resizing_labels_never_invents_ids():
    labels = np.zeros((10, 10), np.int32)
    labels[:, 5:] = 7
    for w, h in ((3, 3), (25, 17)):
        out = fields.resize(labels, w, h)
        assert out.shape == (h, w) and out.dtype == np.int32
        assert set(np.unique(out)) == {0, 7}


def test_enlarging_a_mask_does_not_ring():
    mask = np.zeros((16, 16), np.float32)
    mask[:, 8:] = 1
    out = fields.resize(mask, 64, 64)
    assert out.min() >= 0 and out.max() <= 1


def test_resize_is_a_no_op_at_the_same_size():
    a = np.zeros((4, 5, 3), np.float32)
    assert fields.resize(a, 5, 4) is a


def test_visualize_shapes_and_ranges():
    rng = np.random.default_rng(0)
    for arr in (rng.random((8, 9), dtype=np.float32), rng.normal(size=(8, 9, 2)).astype(np.float32),
                rng.integers(0, 5, (8, 9)).astype(np.int32)):
        out = fields.visualize(arr)
        assert out.shape == (8, 9, 3) and out.dtype == np.float32
        assert out.min() >= 0 and out.max() <= 1


def test_visualize_vectors_by_direction_and_length():
    v = np.zeros((1, 3, 2), np.float32)
    v[0, 0] = (1, 0)   # right: red
    v[0, 1] = (-1, 0)  # left: cyan
    out = fields.visualize(v)
    assert out[0, 0, 0] > 0.9 and out[0, 0, 1] < 0.05
    assert out[0, 1, 0] < 0.05 and out[0, 1, 2] > 0.9
    np.testing.assert_array_equal(out[0, 2], 0)  # no length: black


def test_visualize_labels_zero_is_black_and_ids_are_stable():
    labels = np.array([[0, 1, 2, 1]], np.int32)
    out = fields.visualize(labels)
    np.testing.assert_array_equal(out[0, 0], 0)
    np.testing.assert_array_equal(out[0, 1], out[0, 3])
    assert not np.allclose(out[0, 1], out[0, 2])


def test_visualize_passes_images_through():
    img = np.zeros((2, 2, 4), np.float32)
    assert fields.visualize(img) is img


# --- align --------------------------------------------------------------------------

def _marked(h, w):
    a = np.zeros((h, w, 4), np.float32)
    a[..., 3] = 1
    a[h // 2, w // 2, 0] = 1  # centre marker
    return a


@pytest.mark.parametrize("mode", align.MODES)
def test_place_returns_canvas_size(mode):
    out = align.place(_marked(30, 60), 40, 40, mode)
    assert out.shape == (40, 40, 4)


def test_fit_pads_with_transparency_and_fill_covers():
    src = np.ones((20, 40, 4), np.float32)
    fit = align.place(src, 40, 40, "fit")  # 40 × 20 band in the middle
    assert fit[0, 0, 3] == 0 and fit[20, 20, 3] == pytest.approx(1, abs=1e-3)
    fill = align.place(src, 40, 40, "fill")
    assert fill[..., 3].min() > 0.99


def test_center_crops_and_pads_without_scaling():
    src = _marked(10, 50)
    out = align.place(src, 30, 30, "center")
    assert out[15, 15, 0] == 1  # marker stays at the centre
    assert out[0, 0, 3] == 0 and out[15, 0, 3] == 1


def test_stretch_scales_vectors_per_axis():
    v = np.ones((10, 20, 2), np.float32)
    out = align.place(v, 40, 30, "stretch")
    np.testing.assert_allclose(out[..., 0], 2.0, rtol=1e-4)
    np.testing.assert_allclose(out[..., 1], 3.0, rtol=1e-4)


def test_unknown_mode_is_an_error():
    with pytest.raises(ValueError, match="align mode"):
        align.place(np.zeros((2, 2, 3), np.float32), 4, 4, "tile")


def test_accepts_a_choice_of_types():
    assert fields.accepts("image|scalar", "rgba") and fields.accepts("image|scalar", "scalar")
    assert not fields.accepts("image|scalar", "vector")
