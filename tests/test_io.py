import numpy as np
import OpenImageIO as oiio
import pytest

from imgfx import io


def test_srgb_curve_key_points():
    x = np.array([0.0, 0.04045, 0.5, 1.0], np.float32)
    lin = io.srgb_to_linear(x)
    np.testing.assert_allclose(lin, [0.0, 0.04045 / 12.92, 0.21404114, 1.0], rtol=1e-5, atol=1e-7)


def test_srgb_round_trip_including_out_of_range():
    x = np.linspace(-0.2, 3.0, 2001, dtype=np.float32)
    np.testing.assert_allclose(io.srgb_to_linear(io.linear_to_srgb(x)), x, rtol=1e-5, atol=1e-6)
    assert np.all(np.isfinite(io.srgb_to_linear(x)))


def test_in_place_conversion_on_large_array_uses_strips():
    x = np.random.default_rng(0).random((1000, 7, 3), dtype=np.float32)
    expected = io.srgb_to_linear(x.copy())
    io.srgb_to_linear(x, out=x)
    np.testing.assert_array_equal(x, expected)


def test_load_8bit_rgb_is_linearized(tmp_path, write_img):
    data = np.full((4, 5, 3), 128, np.uint8)
    img, info = io.load_image(write_img(tmp_path / "g.png", data))
    assert img.dtype == np.float32 and img.shape == (4, 5, 3)
    np.testing.assert_allclose(img, io.srgb_to_linear(np.float32(128 / 255)), rtol=1e-5)
    assert info.decoded_srgb and (info.width, info.height, info.channels) == (5, 4, 3)


def test_load_rgba_png_linearizes_then_premultiplies(tmp_path, write_img):
    data = np.zeros((2, 2, 4), np.uint8)
    data[...] = (255, 128, 0, 128)
    img, _ = io.load_image(write_img(tmp_path / "a.png", data))
    a = 128 / 255
    expected = [1.0 * a, io.srgb_to_linear(np.float32(128 / 255)) * a, 0.0, a]
    np.testing.assert_allclose(img[0, 0], expected, rtol=1e-5)


def test_load_grayscale_expands_to_rgb(tmp_path, write_img):
    img, _ = io.load_image(write_img(tmp_path / "gray.png", np.full((3, 3), 255, np.uint8)))
    assert img.shape == (3, 3, 3)
    np.testing.assert_allclose(img, 1.0)


def test_load_gray_alpha(tmp_path, write_img):
    data = np.zeros((2, 2, 2), np.uint8)
    data[...] = (255, 51)
    spec_path = tmp_path / "ga.png"
    img, _ = io.load_image(write_img(spec_path, data))
    assert img.shape == (2, 2, 4)
    np.testing.assert_allclose(img[0, 0], [0.2, 0.2, 0.2, 0.2], rtol=1e-5)


def test_load_float_exr_is_left_linear(tmp_path, write_img):
    data = np.full((2, 3, 3), 2.5, np.float32)
    img, info = io.load_image(write_img(tmp_path / "hdr.exr", data, fmt=oiio.HALF, unassociated=False))
    np.testing.assert_allclose(img, 2.5)
    assert not info.decoded_srgb


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(io.ImageLoadError):
        io.load_image(tmp_path / "missing.png")


def test_display_conversion_unpremultiplies_and_encodes():
    a = 0.5
    mid = float(io.srgb_to_linear(np.float32(128 / 255)))
    img = np.array([[[mid * a, 0.0, 1.0 * a, a], [0.0, 0.0, 0.0, 0.0]]], np.float32)
    out = io.to_display_u8(img)
    assert out.dtype == np.uint8 and out.shape == (1, 2, 4)
    np.testing.assert_array_equal(out[0, 0], [128, 0, 255, 128])
    np.testing.assert_array_equal(out[0, 1], [0, 0, 0, 0])


def test_display_conversion_clamps_and_handles_rgb_and_scalar():
    rgb = np.array([[[2.0, -1.0, 1.0]]], np.float32)
    np.testing.assert_array_equal(io.to_display_u8(rgb)[0, 0], [255, 0, 255, 255])
    scalar = np.array([[1.0]], np.float32)
    np.testing.assert_array_equal(io.to_display_u8(scalar)[0, 0], [255, 255, 255, 255])
