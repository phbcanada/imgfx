import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import OpenImageIO as oiio
import pytest

from imgfx import io
from imgfx.color import srgb_to_linear


def test_load_8bit_rgb_is_linearized(tmp_path, write_img):
    data = np.full((4, 5, 3), 128, np.uint8)
    img, info = io.load_image(write_img(tmp_path / "g.png", data))
    assert img.dtype == np.float32 and img.shape == (4, 5, 3)
    np.testing.assert_allclose(img, srgb_to_linear(np.float32(128 / 255)), rtol=1e-5)
    assert info.decoded_srgb and (info.width, info.height, info.channels) == (5, 4, 3)


def test_load_keeps_srgb_primaries(tmp_path, write_img):
    data = np.zeros((1, 1, 3), np.uint8)
    data[...] = (255, 0, 0)
    img, _ = io.load_image(write_img(tmp_path / "red.png", data))
    np.testing.assert_allclose(img[0, 0], np.float32([1, 0, 0]), rtol=1e-5)


def test_load_rgba_png_linearizes_then_premultiplies(tmp_path, write_img):
    data = np.zeros((2, 2, 4), np.uint8)
    data[...] = (255, 128, 0, 128)
    img, _ = io.load_image(write_img(tmp_path / "a.png", data))
    a = 128 / 255
    rgb = np.float32([1.0, srgb_to_linear(np.float32(128 / 255)), 0.0]) * a
    np.testing.assert_allclose(img[0, 0], [*rgb, a], rtol=1e-5, atol=1e-7)


def test_load_grayscale_expands_to_rgb(tmp_path, write_img):
    img, _ = io.load_image(write_img(tmp_path / "gray.png", np.full((3, 3), 255, np.uint8)))
    assert img.shape == (3, 3, 3)
    np.testing.assert_allclose(img, 1.0, rtol=1e-5)


def test_load_gray_alpha(tmp_path, write_img):
    data = np.zeros((2, 2, 2), np.uint8)
    data[...] = (255, 51)
    img, _ = io.load_image(write_img(tmp_path / "ga.png", data))
    assert img.shape == (2, 2, 4)
    np.testing.assert_allclose(img[0, 0], [0.2, 0.2, 0.2, 0.2], rtol=1e-5)


def test_load_float_exr_is_left_linear(tmp_path, write_img):
    data = np.full((2, 3, 3), 2.5, np.float32)
    data[0, 0] = (1.0, 0.0, 0.0)
    img, info = io.load_image(write_img(tmp_path / "hdr.exr", data, fmt=oiio.HALF, unassociated=False))
    np.testing.assert_allclose(img[1, 1], 2.5, rtol=1e-5)
    np.testing.assert_allclose(img[0, 0], np.float32([1, 0, 0]), rtol=1e-3)
    assert not info.decoded_srgb


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(io.ImageLoadError):
        io.load_image(tmp_path / "missing.png")


def test_display_conversion_unpremultiplies_and_encodes():
    a = 0.5
    mid = float(srgb_to_linear(np.float32(128 / 255)))
    srgb_linear = np.array([mid, 0.0, 1.0], np.float32)
    img = np.zeros((1, 2, 4), np.float32)
    img[0, 0, :3] = np.float32(srgb_linear) * a
    img[0, 0, 3] = a
    out = io.to_display_u8(img)
    assert out.dtype == np.uint8 and out.shape == (1, 2, 4)
    np.testing.assert_allclose(out[0, 0], [128, 0, 255, 128], atol=1)
    np.testing.assert_array_equal(out[0, 1], [0, 0, 0, 0])


def test_display_conversion_clamps_and_handles_rgb_and_scalar():
    rgb = np.array([[[2.0, 2.0, 2.0], [0.0, 1.0, 0.0]]], np.float32)
    out = io.to_display_u8(rgb)
    np.testing.assert_array_equal(out[0, 0], [255, 255, 255, 255])
    np.testing.assert_array_equal(out[0, 1], [0, 255, 0, 255])
    # Out of gamut (negative) channels clip to 0 on screen.
    np.testing.assert_array_equal(io.to_display_u8(np.array([[[-0.5, 1.0, 0.0]]], np.float32))[0, 0], [0, 255, 0, 255])
    scalar = np.array([[1.0]], np.float32)
    np.testing.assert_array_equal(io.to_display_u8(scalar)[0, 0], [255, 255, 255, 255])


# --- raw ---------------------------------------------------------------------

def _sizes(flip=0, crop=(0, 0, 0, 0)):
    top, left, h, w = crop
    return SimpleNamespace(flip=flip, crop_top_margin=top, crop_left_margin=left, crop_height=h, crop_width=w)


def test_crop_and_orient_crops_before_rotating():
    rgb = np.arange(6 * 8 * 3).reshape(6, 8, 3)
    out = io.crop_and_orient(rgb, _sizes(flip=6, crop=(1, 2, 4, 5)))
    np.testing.assert_array_equal(out, np.rot90(rgb[1:5, 2:7], -1))
    assert out.shape == (5, 4, 3)


@pytest.mark.parametrize("flip, k", [(0, 0), (3, 2), (5, 1), (6, -1)])
def test_crop_and_orient_rotations(flip, k):
    rgb = np.arange(3 * 4 * 3).reshape(3, 4, 3)
    np.testing.assert_array_equal(io.crop_and_orient(rgb, _sizes(flip=flip)), np.rot90(rgb, k))


def test_raw_extension_routes_to_libraw(tmp_path):
    bogus = tmp_path / "x.NEF"
    bogus.write_bytes(b"not a raw file")
    with pytest.raises(io.ImageLoadError, match="raw"):
        io.load_image(bogus)


RAW_SAMPLE = os.environ.get("IMGFX_RAW_SAMPLE")


@pytest.mark.skipif(not RAW_SAMPLE, reason="set IMGFX_RAW_SAMPLE to a raw file to run")
def test_load_real_raw_file():
    img, info = io.load_image(Path(RAW_SAMPLE))
    assert img.dtype == np.float32 and img.ndim == 3 and img.shape[2] == 3
    assert (info.height, info.width) == img.shape[:2]
    # Gamut compression leaves no negatives; saturated colours may exceed 1 in sRGB.
    assert img.min() >= -1e-4 and np.isfinite(img).all()


def test_referred_kind_is_recorded(tmp_path, write_img):
    _, png = io.load_image(write_img(tmp_path / "a.png", np.full((2, 2, 3), 128, np.uint8)))
    _, exr = io.load_image(write_img(tmp_path / "a.exr", np.full((2, 2, 3), 0.5, np.float32), fmt=oiio.HALF, unassociated=False))
    assert png.referred == "display" and exr.referred == "scene"


@pytest.mark.skipif(not RAW_SAMPLE, reason="set IMGFX_RAW_SAMPLE to a raw file to run")
def test_raw_is_scene_referred():
    _, info = io.load_image(Path(RAW_SAMPLE))
    assert info.referred == "scene"


# --- export ------------------------------------------------------------------

def _ramp_rgba():
    rng = np.random.default_rng(1)
    rgb = rng.uniform(0, 1, (12, 16, 3)).astype(np.float32)
    a = np.linspace(0, 1, 16, dtype=np.float32)[None, :, None].repeat(12, 0)
    return np.concatenate([rgb * a, a], axis=2)  # premultiplied


@pytest.mark.parametrize("ext,tol", [(".exr", 2e-3), (".tif", 2e-4), (".png", 0.02)])
def test_save_round_trips_rgba(tmp_path, ext, tol):
    from imgfx.io import save_image
    img = _ramp_rgba()
    path = tmp_path / f"out{ext}"
    save_image(path, img)
    back, info = io.load_image(path)
    assert back.shape == img.shape
    # Compare colour where alpha is high enough for 8-bit straight alpha to hold it.
    visible = img[..., 3] > 0.2
    np.testing.assert_allclose(back[visible], img[visible], atol=tol)
    np.testing.assert_allclose(back[..., 3], img[..., 3], atol=tol)
    assert not list(tmp_path.glob(".*partial*"))


def test_save_exr_keeps_values_above_one_and_float32(tmp_path):
    from imgfx.io import save_image
    img = np.full((4, 5, 3), 7.25, np.float32)
    img[0, 0] = 1 / 3
    save_image(tmp_path / "a.exr", img, half=False)
    back, info = io.load_image(tmp_path / "a.exr")
    assert info.referred == "scene"
    np.testing.assert_array_equal(back, img)


def test_save_jpeg_drops_alpha(tmp_path):
    from imgfx.io import save_image
    img = _ramp_rgba()
    save_image(tmp_path / "a.jpg", img)
    back, _ = io.load_image(tmp_path / "a.jpg")
    assert back.shape == (12, 16, 3)


def test_save_fields(tmp_path):
    import OpenImageIO as oiio
    from imgfx.io import save_image
    scalar = np.linspace(0, 1, 20, dtype=np.float32).reshape(4, 5)
    vector = np.stack([scalar * 300, -scalar], axis=2)
    labels = np.arange(20, dtype=np.int32).reshape(4, 5)
    save_image(tmp_path / "s.exr", scalar, half=False)
    save_image(tmp_path / "v.exr", vector)
    save_image(tmp_path / "l.exr", labels)
    for name, arr, channels in [("s", scalar, ("Y",)), ("v", vector, ("u", "v")), ("l", labels, ("id",))]:
        buf = oiio.ImageBuf(str(tmp_path / f"{name}.exr"))
        assert tuple(buf.spec().channelnames) == channels
        got = buf.get_pixels(oiio.UINT if name == "l" else oiio.FLOAT)
        np.testing.assert_array_equal(got.reshape(arr.shape), arr)
    save_image(tmp_path / "s.png", scalar)
    back, _ = io.load_image(tmp_path / "s.png")  # grey, sRGB-encoded: decodes back to the values
    np.testing.assert_allclose(back[..., 0], scalar, atol=0.01)
    save_image(tmp_path / "v.tif", vector)
    save_image(tmp_path / "l.png", labels)
    assert io.load_image(tmp_path / "l.png")[0].shape == (4, 5, 3)


def test_save_rejects_unknown_extension(tmp_path):
    from imgfx.io import ImageSaveError, save_image
    with pytest.raises(ImageSaveError):
        save_image(tmp_path / "a.bmp", np.zeros((2, 2, 3), np.float32))


_PROFILES = Path("/System/Library/ColorSync/Profiles")


@pytest.mark.skipif(not _PROFILES.is_dir(), reason="needs macOS's ColorSync profiles")
@pytest.mark.parametrize(
    "profile, warns", [("Display P3.icc", True), ("sRGB Profile.icc", False)]
)
def test_embedded_icc_profile_is_named_and_warned_unless_srgb(tmp_path, caplog, profile, warns):
    icc = np.frombuffer((_PROFILES / profile).read_bytes(), np.uint8)
    path = tmp_path / "tagged.jpg"
    spec = oiio.ImageSpec(4, 4, 3, oiio.UINT8)
    spec.attribute("ICCProfile", oiio.TypeDesc(f"uint8[{icc.size}]"), icc)
    out = oiio.ImageOutput.create(str(path))
    assert out.open(str(path), spec), out.geterror()
    assert out.write_image(np.full((4, 4, 3), 128, np.uint8))
    out.close()

    with caplog.at_level("DEBUG", logger="imgfx.io"):
        img, _ = io.load_image(path)
    np.testing.assert_allclose(img, srgb_to_linear(np.float32(128 / 255)), atol=0.01)
    records = [r for r in caplog.records if "ICC profile" in r.getMessage()]
    assert len(records) == 1
    assert (records[0].levelname == "WARNING") == warns
    if warns:
        assert "Display P3" in records[0].getMessage()
