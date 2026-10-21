"""Image load/save and color conversion.

Everything past `load_image` is linear-light float32 with premultiplied alpha.
sRGB appears only on the way in (decoding) and on the way out (`to_display_u8`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import OpenImageIO as oiio

log = logging.getLogger(__name__)

# Row strips keep temporaries small when converting very large images in place.
_STRIP_ROWS = 256

_FLOAT_TYPES = (oiio.FLOAT, oiio.HALF, oiio.DOUBLE)


class ImageLoadError(Exception):
    pass


@dataclass(frozen=True)
class ImageInfo:
    path: Path
    width: int
    height: int
    channels: int          # channels in the returned array: 3 or 4
    colorspace: str        # as tagged in the file, or "" if untagged
    decoded_srgb: bool     # True if the sRGB curve was removed on load


# --- transfer functions ------------------------------------------------------

def _srgb_to_linear_block(x: np.ndarray) -> np.ndarray:
    # The linear segment also covers negatives, so out-of-range values round-trip.
    return np.where(
        x <= np.float32(0.04045),
        x * np.float32(1 / 12.92),
        ((np.maximum(x, np.float32(0.04045)) + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4),
    )


def _linear_to_srgb_block(x: np.ndarray) -> np.ndarray:
    return np.where(
        x <= np.float32(0.0031308),
        x * np.float32(12.92),
        np.float32(1.055) * np.maximum(x, np.float32(0.0031308)) ** np.float32(1 / 2.4) - np.float32(0.055),
    )


def _apply_in_strips(fn, x: np.ndarray, out: np.ndarray | None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if out is None:
        out = np.empty_like(x)
    if x.ndim == 0 or x.shape[0] <= _STRIP_ROWS:
        out[...] = fn(x)
        return out
    for y in range(0, x.shape[0], _STRIP_ROWS):
        out[y:y + _STRIP_ROWS] = fn(x[y:y + _STRIP_ROWS])
    return out


def srgb_to_linear(x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Exact piecewise sRGB decode. `out` may be `x` for in-place conversion."""
    return _apply_in_strips(_srgb_to_linear_block, x, out)


def linear_to_srgb(x: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """Exact piecewise sRGB encode. `out` may be `x` for in-place conversion."""
    return _apply_in_strips(_linear_to_srgb_block, x, out)


# --- alpha -------------------------------------------------------------------

def premultiply_inplace(rgba: np.ndarray) -> None:
    for y in range(0, rgba.shape[0], _STRIP_ROWS):
        strip = rgba[y:y + _STRIP_ROWS]
        strip[..., :3] *= strip[..., 3:4]


def unpremultiply_inplace(rgba: np.ndarray) -> None:
    for y in range(0, rgba.shape[0], _STRIP_ROWS):
        strip = rgba[y:y + _STRIP_ROWS]
        a = strip[..., 3:4]
        np.divide(strip[..., :3], a, out=strip[..., :3], where=a > 0)
        strip[..., :3][np.broadcast_to(a <= 0, strip[..., :3].shape)] = 0


# --- loading -----------------------------------------------------------------

def _is_linear_tag(colorspace: str) -> bool:
    cs = colorspace.lower()
    return cs.startswith("lin") or "linear" in cs or cs in ("raw", "data")


def _to_rgb_or_rgba(data: np.ndarray, alpha_channel: int) -> np.ndarray:
    """Rearrange to H×W×3 or H×W×4 (alpha last), avoiding copies in the common cases."""
    nch = data.shape[2]
    if nch == 3 and alpha_channel < 0:
        return data
    if nch == 4 and alpha_channel == 3:
        return data
    color = [i for i in range(nch) if i != alpha_channel]
    if len(color) >= 3:
        rgb = data[..., color[:3]]
    else:
        rgb = np.repeat(data[..., color[:1]], 3, axis=2)
    if alpha_channel < 0:
        return np.ascontiguousarray(rgb, dtype=np.float32)
    return np.concatenate([rgb, data[..., alpha_channel:alpha_channel + 1]], axis=2)


def load_image(path: str | Path) -> tuple[np.ndarray, ImageInfo]:
    """Load an image as linear float32, H×W×3 or H×W×4 with premultiplied alpha."""
    path = Path(path)
    config = oiio.ImageSpec()
    # Ask for alpha exactly as stored, so we can linearize before premultiplying.
    config.attribute("oiio:UnassociatedAlpha", 1)
    inp = oiio.ImageInput.open(str(path), config)
    if inp is None:
        raise ImageLoadError(f"Cannot open {path}: {oiio.geterror()}")
    try:
        spec = inp.spec()
        data = inp.read_image(0, 0, 0, spec.nchannels, oiio.FLOAT)
        if data is None:
            raise ImageLoadError(f"Cannot read {path}: {inp.geterror()}")
    finally:
        inp.close()

    if data.ndim == 2:
        data = data[..., np.newaxis]
    img = _to_rgb_or_rgba(data, spec.alpha_channel)
    has_alpha = img.shape[2] == 4

    colorspace = spec.get_string_attribute("oiio:ColorSpace", "")
    is_float = spec.format.basetype in _FLOAT_TYPES
    decode_srgb = not is_float and not _is_linear_tag(colorspace)
    unassociated = spec.get_int_attribute("oiio:UnassociatedAlpha", 0) == 1

    if decode_srgb:
        cs = colorspace.lower()
        if cs and "srgb" not in cs:
            log.warning("%s: colorspace %r treated as sRGB", path.name, colorspace)
        if spec.getattribute("ICCProfile") is not None:
            log.info("%s: embedded ICC profile ignored (assuming sRGB)", path.name)
        if has_alpha and not unassociated:
            # Premultiplied in encoded space: undo, decode, redo.
            unpremultiply_inplace(img)
            unassociated = True
        srgb_to_linear(img[..., :3], out=img[..., :3])

    if has_alpha and unassociated:
        premultiply_inplace(img)

    info = ImageInfo(
        path=path,
        width=spec.width,
        height=spec.height,
        channels=img.shape[2],
        colorspace=colorspace,
        decoded_srgb=decode_srgb,
    )
    return img, info


# --- display -----------------------------------------------------------------

def to_display_u8(img: np.ndarray) -> np.ndarray:
    """Linear premultiplied float (rgb, rgba or scalar) -> sRGB uint8 RGBA, straight alpha."""
    if img.ndim == 2:
        img = img[..., np.newaxis]
    h, w, nch = img.shape
    out = np.empty((h, w, 4), np.uint8)
    for y in range(0, h, _STRIP_ROWS):
        block = img[y:y + _STRIP_ROWS].astype(np.float32, copy=False)
        dst = out[y:y + _STRIP_ROWS]
        rgb = block[..., :3] if nch >= 3 else np.repeat(block[..., :1], 3, axis=2)
        if nch == 4:
            a = block[..., 3:4]
            rgb = np.divide(rgb, a, out=np.zeros_like(rgb), where=a > 0)
            dst[..., 3] = np.clip(a[..., 0] * 255 + 0.5, 0, 255)
        else:
            dst[..., 3] = 255
        dst[..., :3] = np.clip(_linear_to_srgb_block(rgb) * 255 + 0.5, 0, 255)
    return out
