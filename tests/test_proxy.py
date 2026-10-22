import os

import numpy as np
import pytest

from imgfx import proxy
from imgfx.io import ImageLoadError


@pytest.mark.parametrize(
    "size, expected",
    [
        ((6000, 4000), (2000, 1333, 1 / 3)),
        ((4000, 6000), (1333, 2000, 1 / 3)),
        ((1500, 800), (1500, 800, 1.0)),
        ((2000, 2000), (2000, 2000, 1.0)),
        ((100000, 10), (2000, 1, 0.02)),
    ],
)
def test_proxy_size(size, expected):
    pw, ph, scale = proxy.proxy_size(*size, 2000)
    assert (pw, ph) == expected[:2]
    assert scale == pytest.approx(expected[2])


def test_make_proxy_shape_and_mean():
    rng = np.random.default_rng(1)
    img = rng.random((600, 900, 4), dtype=np.float32)
    small, scale = proxy.make_proxy(img, 300)
    assert small.shape == (200, 300, 4) and small.dtype == np.float32
    assert scale == pytest.approx(1 / 3)
    np.testing.assert_allclose(small.mean(axis=(0, 1)), img.mean(axis=(0, 1)), atol=2e-3)


def test_make_proxy_averages_in_linear_light():
    # 1-pixel black/white stripes in linear light average to 0.5 linear,
    # not to the 0.5 *sRGB* value a naive gamma-space resize would give.
    img = np.zeros((400, 400, 3), np.float32)
    img[:, ::2] = 1.0
    small, _ = proxy.make_proxy(img, 100)
    np.testing.assert_allclose(small[10:-10, 10:-10], 0.5, atol=0.01)


def test_make_proxy_small_image_is_untouched():
    img = np.ones((10, 20, 3), np.float32)
    small, scale = proxy.make_proxy(img, 2000)
    assert small is img and scale == 1.0


def test_make_proxy_scalar():
    small, _ = proxy.make_proxy(np.ones((400, 200), np.float32), 100)
    assert small.shape == (100, 50)


@pytest.fixture
def big_png(tmp_path, write_img):
    data = np.random.default_rng(2).integers(0, 256, (300, 450, 3), dtype=np.uint8)
    return write_img(tmp_path / "src.png", data)


def test_get_proxy_builds_then_hits_cache(tmp_path, big_png, monkeypatch):
    cache = tmp_path / "cache"
    p1 = proxy.get_proxy(big_png, 150, cache)
    assert p1.image.shape == (100, 150, 3)
    assert (p1.full_width, p1.full_height) == (450, 300)
    assert len(list(cache.glob("*.npz"))) == 1

    def fail(*a, **k):
        raise AssertionError("should have used the cache")

    monkeypatch.setattr(proxy, "load_image", fail)
    p2 = proxy.get_proxy(big_png, 150, cache)
    np.testing.assert_array_equal(p1.image, p2.image)
    assert p2.scale == pytest.approx(p1.scale)
    assert (p2.full_width, p2.full_height) == (450, 300)


def test_get_proxy_rebuilds_when_file_changes(tmp_path, big_png):
    cache = tmp_path / "cache"
    proxy.get_proxy(big_png, 150, cache)
    st = big_png.stat()
    os.utime(big_png, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    proxy.get_proxy(big_png, 150, cache)
    assert len(list(cache.glob("*.npz"))) == 2


def test_cache_key_depends_on_proxy_size(big_png):
    assert proxy.cache_key(big_png, 1000) != proxy.cache_key(big_png, 2000)


def test_corrupt_cache_file_is_rebuilt(tmp_path, big_png):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / f"{proxy.cache_key(big_png, 150)}.npz").write_bytes(b"garbage")
    p = proxy.get_proxy(big_png, 150, cache)
    assert p.image.shape == (100, 150, 3)


def test_get_proxy_missing_file_raises_load_error(tmp_path):
    with pytest.raises(ImageLoadError, match="Cannot open"):
        proxy.get_proxy(tmp_path / "missing.png", 150, tmp_path / "cache")


def test_proxy_keeps_the_referred_kind_through_the_cache(tmp_path, big_png):
    cache = tmp_path / "cache"
    assert proxy.get_proxy(big_png, 150, cache).referred == "display"
    assert proxy.get_proxy(big_png, 150, cache).referred == "display"  # from the cache


def test_make_proxy_at_a_given_scale_never_enlarges():
    img = np.ones((400, 200, 3), np.float32)
    small, scale = proxy.make_proxy(img, scale=0.25)
    assert small.shape == (100, 50, 3) and scale == 0.25
    same, scale = proxy.make_proxy(img, scale=2.0)
    assert same is img and scale == 1.0


def test_get_proxy_at_a_shared_scale(tmp_path, big_png):
    cache = tmp_path / "cache"
    default = proxy.get_proxy(big_png, 150, cache)
    shared = proxy.get_proxy(big_png, 150, cache, scale=default.scale / 2)
    assert shared.scale == pytest.approx(default.scale / 2)
    assert shared.image.shape[1] == round(default.full_width * default.scale / 2)
    assert proxy.cache_key(big_png, 150, 0.1) != proxy.cache_key(big_png, 150, 0.2)
    assert proxy.cache_key(big_png, 150, 0.1) != proxy.cache_key(big_png, 150)
