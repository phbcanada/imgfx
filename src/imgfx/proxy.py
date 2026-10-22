"""Proxy generation and on-disk cache.

A proxy is the linear premultiplied image downsampled (in linear light) so
its long side is at most `max_long_side`. Proxies are cached as uncompressed
.npz files keyed by source path, mtime, size and proxy size.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import OpenImageIO as oiio

from imgfx.io import ImageLoadError, load_image

log = logging.getLogger(__name__)

DEFAULT_MAX_LONG_SIDE = 2000
# Bump when the proxy contents change (filter, color handling, file layout).
CACHE_VERSION = 4  # 4: linear sRGB working space (was ProPhoto)


@dataclass(frozen=True)
class Proxy:
    image: np.ndarray      # linear float32, premultiplied, H×W×3 or H×W×4
    scale: float           # proxy size / full size (1.0 if not downsampled)
    full_width: int
    full_height: int
    source: Path
    referred: str = "scene"  # "display" or "scene" (see imgfx.io.ImageInfo)


def proxy_size(width: int, height: int, max_long_side: int) -> tuple[int, int, float]:
    """Return (proxy_width, proxy_height, scale) for a full-resolution size."""
    long_side = max(width, height)
    if long_side <= max_long_side:
        return width, height, 1.0
    scale = max_long_side / long_side
    return max(1, round(width * scale)), max(1, round(height * scale)), scale


def make_proxy(
    img: np.ndarray, max_long_side: int = DEFAULT_MAX_LONG_SIDE, scale: float | None = None
) -> tuple[np.ndarray, float]:
    """Downsample a linear image with a Lanczos3 filter. Returns (proxy, scale).

    By default the long side becomes at most `max_long_side`. With `scale`, the proxy is
    that fraction of full size instead (never enlarged), so several files can share one
    scale.
    """
    h, w = img.shape[:2]
    if scale is None:
        pw, ph, scale = proxy_size(w, h, max_long_side)
    else:
        scale = min(scale, 1.0)
        pw, ph = max(1, round(w * scale)), max(1, round(h * scale))
    if scale == 1.0:
        return img, 1.0
    nch = 1 if img.ndim == 2 else img.shape[2]
    src = oiio.ImageBuf(np.ascontiguousarray(img, dtype=np.float32))
    dst = oiio.ImageBufAlgo.resize(src, filtername="lanczos3", roi=oiio.ROI(0, pw, 0, ph, 0, 1, 0, nch))
    if dst.has_error:
        raise RuntimeError(f"Resize failed: {dst.geterror()}")
    out = dst.get_pixels(oiio.FLOAT)
    if img.ndim == 2:
        out = out[..., 0]
    return np.ascontiguousarray(out), scale


def default_cache_dir() -> Path:
    env = os.environ.get("IMGFX_CACHE_DIR")
    if env:
        return Path(env)
    repo = Path(__file__).resolve().parents[2]
    if (repo / "pyproject.toml").exists():
        return repo / ".cache" / "proxies"
    return Path.home() / ".cache" / "imgfx" / "proxies"


def cache_key(path: Path, max_long_side: int, scale: float | None = None) -> str:
    st = path.stat()
    size = f"long {max_long_side}" if scale is None else f"scale {min(scale, 1.0):.6f}"
    raw = f"{CACHE_VERSION}|{path.resolve()}|{st.st_mtime_ns}|{st.st_size}|{size}"
    return hashlib.sha1(raw.encode()).hexdigest()


def _read_cached(file: Path, source: Path) -> Proxy | None:
    try:
        with np.load(file) as npz:
            full_w, full_h = (int(v) for v in npz["full_size"])
            return Proxy(npz["image"], float(npz["scale"]), full_w, full_h, source, str(npz["referred"]))
    except FileNotFoundError:
        return None
    except Exception as e:  # truncated or stale file: rebuild
        log.warning("Ignoring unreadable proxy cache %s: %s", file.name, e)
        return None


def _write_cached(file: Path, proxy: Proxy) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=file.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(
                f,
                image=proxy.image,
                scale=np.float64(proxy.scale),
                full_size=np.array([proxy.full_width, proxy.full_height], np.int64),
                referred=np.array(proxy.referred),
            )
        os.replace(tmp, file)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def get_proxy(
    path: str | Path,
    max_long_side: int = DEFAULT_MAX_LONG_SIDE,
    cache_dir: Path | None = None,
    scale: float | None = None,
) -> Proxy:
    """Return the proxy for an image file, from the cache if it is current.

    Its long side is at most `max_long_side`, or with `scale` it is that fraction of
    full size (the canvas scale, so every file's proxy shares it).
    """
    path = Path(path)
    cache_dir = cache_dir or default_cache_dir()
    try:
        file = cache_dir / f"{cache_key(path, max_long_side, scale)}.npz"
    except OSError as e:
        raise ImageLoadError(f"Cannot open {path}: {e.strerror}") from e

    t0 = time.perf_counter()
    cached = _read_cached(file, path)
    if cached is not None:
        log.debug("%s: proxy from cache (%s) in %.0f ms", path.name, file.name, (time.perf_counter() - t0) * 1000)
        return cached

    log.info("%s: no cached proxy, decoding full image…", path.name)
    img, info = load_image(path)
    t1 = time.perf_counter()
    log.info("%s: decoded %d × %d in %.2f s", path.name, info.width, info.height, t1 - t0)
    small, scale = make_proxy(img, max_long_side, scale)
    del img
    t2 = time.perf_counter()
    proxy = Proxy(small, scale, info.width, info.height, path, info.referred)
    try:
        _write_cached(file, proxy)
    except OSError as e:
        log.warning("Could not write proxy cache for %s: %s", path.name, e)
    t3 = time.perf_counter()
    h, w = small.shape[:2]
    if max(w, h) > 2 * max_long_side:
        log.warning("%s: proxy is %d × %d, much larger than usual: the file is far larger than the canvas file",
                    path.name, w, h)
    log.info(
        "%s: proxy %d × %d (scale %.3f), downsample %.2f s, cache write %.2f s",
        path.name, w, h, scale, t2 - t1, t3 - t2,
    )
    return proxy
