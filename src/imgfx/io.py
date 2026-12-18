"""Image load/save and conversion into and out of the working space.

Everything past `load_image` is linear sRGB (Rec.709 primaries) float32 with
premultiplied alpha (see `imgfx.color`). The sRGB curve appears only on the way
in (decoding ordinary files) and on the way out (`to_display_u8`).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
import rawpy

from imgfx import color
from imgfx.color import STRIP_ROWS

log = logging.getLogger(__name__)

_FLOAT_TYPES = (oiio.FLOAT, oiio.HALF, oiio.DOUBLE)

# Camera raw formats, decoded with LibRaw (the PyPI OpenImageIO has no raw reader).
RAW_EXTENSIONS = frozenset(
    {".nef", ".nrw", ".dng", ".cr2", ".cr3", ".arw", ".raf", ".orf", ".rw2", ".pef", ".srw"}
)

# LibRaw orientation codes -> np.rot90 k (counter-clockwise quarter turns).
_RAW_FLIP_ROT90 = {0: 0, 3: 2, 5: 1, 6: -1}


class ImageLoadError(Exception):
    pass


@dataclass(frozen=True)
class ImageInfo:
    path: Path
    width: int
    height: int
    channels: int          # channels in the returned array: 3 or 4
    colorspace: str        # as tagged in the file, "" if untagged, or "camera raw"
    decoded_srgb: bool     # True if the sRGB curve was removed on load
    referred: str          # "display" (an already-rendered image, decoded from sRGB) or
                           # "scene" (raw camera data or linear float: not yet tone mapped)


# --- alpha -------------------------------------------------------------------

def premultiply_inplace(rgba: np.ndarray) -> None:
    for y in range(0, rgba.shape[0], STRIP_ROWS):
        strip = rgba[y:y + STRIP_ROWS]
        strip[..., :3] *= strip[..., 3:4]


def unpremultiply_inplace(rgba: np.ndarray) -> None:
    for y in range(0, rgba.shape[0], STRIP_ROWS):
        strip = rgba[y:y + STRIP_ROWS]
        a = strip[..., 3:4]
        np.divide(strip[..., :3], a, out=strip[..., :3], where=a > 0)
        strip[..., :3][np.broadcast_to(a <= 0, strip[..., :3].shape)] = 0


# --- loading -----------------------------------------------------------------

def load_image(path: str | Path) -> tuple[np.ndarray, ImageInfo]:
    """Load an image as linear sRGB float32, H×W×3 or H×W×4 with premultiplied alpha."""
    path = Path(path)
    if path.suffix.lower() in RAW_EXTENSIONS:
        return _load_raw(path)
    return _load_oiio(path)


def image_long_side(path: str | Path) -> int:
    """The long side of an image as `load_image` would return it, read from its header."""
    path = Path(path)
    if path.suffix.lower() in RAW_EXTENSIONS:
        try:
            with rawpy.imread(str(path)) as raw:
                sz = raw.sizes
                w, h = (sz.crop_width, sz.crop_height) if sz.crop_width and sz.crop_height else (sz.width, sz.height)
        except (rawpy.LibRawError, OSError) as e:
            raise ImageLoadError(f"Cannot read raw file {path}: {e}") from e
        return max(w, h)
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise ImageLoadError(f"Cannot open {path}: {oiio.geterror()}")
    try:
        spec = inp.spec()
        return max(spec.width, spec.height)
    finally:
        inp.close()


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
    color_idx = [i for i in range(nch) if i != alpha_channel]
    if len(color_idx) >= 3:
        rgb = data[..., color_idx[:3]]
    else:
        rgb = np.repeat(data[..., color_idx[:1]], 3, axis=2)
    if alpha_channel < 0:
        return np.ascontiguousarray(rgb, dtype=np.float32)
    return np.concatenate([rgb, data[..., alpha_channel:alpha_channel + 1]], axis=2)


def _check_icc_profile(spec: oiio.ImageSpec, path: Path) -> None:
    """Log an embedded ICC profile, which is not applied: warn unless it is sRGB.

    OpenImageIO decodes the profile's header and description tag into
    `ICCProfile:*` attributes; the description ("sRGB IEC61966-2.1", "Display P3",
    "Adobe RGB (1998)", "ProPhoto RGB") is the only place the profile is named.
    """
    if spec.getattribute("ICCProfile") is None:
        return
    name = spec.get_string_attribute("ICCProfile:profile_description", "").strip()
    if "srgb" in name.lower():
        log.debug("%s: embedded ICC profile %r (sRGB, as assumed)", path.name, name)
    else:
        log.warning(
            "%s: embedded ICC profile %s is not applied; decoded as sRGB, so colours "
            "will be off (re-export in sRGB)",
            path.name,
            repr(name) if name else "(unnamed)",
        )


def _load_oiio(path: Path) -> tuple[np.ndarray, ImageInfo]:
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
        _check_icc_profile(spec, path)
        if has_alpha and not unassociated:
            # Premultiplied in encoded space: undo, decode, redo.
            unpremultiply_inplace(img)
            unassociated = True
        color.srgb_to_linear(img[..., :3], out=img[..., :3])

    if has_alpha and unassociated:
        premultiply_inplace(img)

    # Linear float files are assumed to use Rec.709/sRGB primaries: already the working space.

    info = ImageInfo(
        path=path,
        width=spec.width,
        height=spec.height,
        channels=img.shape[2],
        colorspace=colorspace,
        decoded_srgb=decode_srgb,
        referred="display" if decode_srgb else "scene",
    )
    return img, info


def crop_and_orient(rgb: np.ndarray, sizes) -> np.ndarray:
    """Apply LibRaw's default crop, then its orientation. Returns a view."""
    if sizes.crop_width and sizes.crop_height:
        t, l = sizes.crop_top_margin, sizes.crop_left_margin
        rgb = rgb[t:t + sizes.crop_height, l:l + sizes.crop_width]
    k = _RAW_FLIP_ROT90.get(sizes.flip)
    if k is None:
        log.warning("Unsupported raw orientation %d; leaving image unrotated", sizes.flip)
        k = 0
    return np.rot90(rgb, k) if k else rgb


def _load_raw(path: Path) -> tuple[np.ndarray, ImageInfo]:
    try:
        with rawpy.imread(str(path)) as raw:
            sizes = raw.sizes
            rgb16 = raw.postprocess(
                use_camera_wb=True,
                output_color=rawpy.ColorSpace.ProPhoto,
                gamma=(1, 1),
                no_auto_bright=True,
                output_bps=16,
                highlight_mode=rawpy.HighlightMode.Clip,
                user_flip=0,  # crop first, in sensor orientation, then rotate ourselves
            )
    except (rawpy.LibRawError, OSError) as e:
        raise ImageLoadError(f"Cannot read raw file {path}: {e}") from e

    view = crop_and_orient(rgb16, sizes)
    h, w = view.shape[:2]
    img = np.empty((h, w, 3), np.float32)
    # LibRaw's integer sRGB output would clip saturated colours, so it outputs ProPhoto;
    # we convert to the working space here and compress what falls outside it.
    to_working = np.ascontiguousarray(color.PROPHOTO_TO_WORKING.T)
    for y in range(0, h, STRIP_ROWS):
        strip = img[y:y + STRIP_ROWS]
        np.matmul(view[y:y + STRIP_ROWS] * np.float32(1 / 65535), to_working, out=strip)
        color.compress_gamut(strip, out=strip)
    del rgb16, view

    info = ImageInfo(
        path=path, width=w, height=h, channels=3, colorspace="camera raw", decoded_srgb=False, referred="scene"
    )
    return img, info


# --- display -----------------------------------------------------------------

def to_display_u8(img: np.ndarray) -> np.ndarray:
    """Working-space premultiplied float (rgb, rgba or scalar) -> sRGB uint8 RGBA, straight alpha.

    Values outside 0..1 (out of gamut or brighter than white) are clipped here, for display only.
    """
    if img.ndim == 2:
        img = img[..., np.newaxis]
    h, w, nch = img.shape
    out = np.empty((h, w, 4), np.uint8)
    for y in range(0, h, STRIP_ROWS):
        block = img[y:y + STRIP_ROWS].astype(np.float32, copy=False)
        dst = out[y:y + STRIP_ROWS]
        if nch >= 3:
            rgb = block[..., :3]
        else:
            # Scalar data (masks): show the value as gray.
            rgb = np.repeat(block[..., :1], 3, axis=2)
        if nch == 4:
            a = block[..., 3:4]
            rgb = np.divide(rgb, a, out=np.zeros_like(rgb), where=a > 0)
            dst[..., 3] = np.clip(a[..., 0] * 255 + 0.5, 0, 255)
        else:
            dst[..., 3] = 255
        dst[..., :3] = np.clip(color.linear_to_srgb_block(rgb) * 255 + 0.5, 0, 255)
    return out


# --- export ------------------------------------------------------------------

# Extension -> format. EXR holds the working-space values; the others are sRGB-encoded.
EXPORT_FORMATS = {".exr": "exr", ".tif": "tiff", ".tiff": "tiff", ".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg"}
JPEG_QUALITY = 95


class ImageSaveError(Exception):
    pass


def export_format(path: str | Path) -> str:
    fmt = EXPORT_FORMATS.get(Path(path).suffix.lower())
    if fmt is None:
        raise ImageSaveError(f"Cannot write {Path(path).name}: use one of {', '.join(sorted(EXPORT_FORMATS))}")
    return fmt


def save_image(path: str | Path, array: np.ndarray, half: bool = True) -> None:
    """Write a stage result. The format follows the extension (see EXPORT_FORMATS).

    EXR: the values themselves. Images in linear Rec.709 with premultiplied alpha (EXR's
    convention), half float by default (`half=False`: float32), ZIP compressed. Scalars
    are one channel Y, vectors two float32 channels u, v (pixel offsets), labels one
    uint32 channel id. 16-bit TIFF, 8-bit PNG and JPEG: what the viewer shows, sRGB-
    encoded and tagged sRGB. Images are unpremultiplied (straight alpha; JPEG has none,
    so its colour is the image over black), scalars are grey, vectors and labels their
    flow-colour and segment-colour pictures. The file is written under a temporary name
    and renamed, so an interrupted write never leaves a partial image.
    """
    from imgfx import fields

    path = Path(path)
    fmt = export_format(path)
    kind = fields.data_type(array)
    if kind not in ("rgb", "rgba", "scalar", "vector", "labels"):
        raise ImageSaveError(f"Cannot write {kind}")
    if fmt == "exr":
        data, names, pixel = _exr_data(array, kind, half)
    else:
        data, names = _encoded_data(array, kind, fmt)
        pixel = {"tiff": oiio.UINT16}.get(fmt, oiio.UINT8)
    if data.ndim == 2:
        data = data[..., np.newaxis]  # OIIO reads a 2-D array as rows of interleaved channels
    h, w = data.shape[:2]
    spec = oiio.ImageSpec(w, h, len(names), pixel)
    spec.channelnames = tuple(names)
    spec.alpha_channel = names.index("A") if "A" in names else -1
    if fmt == "exr":
        spec.attribute("compression", "zip")
        if kind in ("rgb", "rgba"):
            spec.attribute("oiio:ColorSpace", "lin_rec709")
    else:
        spec.attribute("oiio:ColorSpace", "sRGB")
        if "A" in names:
            spec.attribute("oiio:UnassociatedAlpha", 1)
        if fmt == "tiff":
            spec.attribute("compression", "zip")
        elif fmt == "jpeg":
            spec.attribute("Compression", f"jpeg:{JPEG_QUALITY}")

    tmp = path.with_name(f".{path.stem}.partial{path.suffix}")
    try:
        out = oiio.ImageOutput.create(str(tmp))
        if out is None:
            raise ImageSaveError(f"Cannot write {path.name}: {oiio.geterror()}")
        if not out.open(str(tmp), spec):
            raise ImageSaveError(f"Cannot write {path}: {out.geterror()}")
        ok = out.write_image(data)
        error = out.geterror()
        out.close()
        if not ok:
            raise ImageSaveError(f"Cannot write {path}: {error}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    log.info("Wrote %s (%d × %d, %s)", path, w, h, ", ".join(names))


def _exr_data(array: np.ndarray, kind: str, half: bool) -> tuple[np.ndarray, list[str], object]:
    if kind == "labels":
        return np.ascontiguousarray(array, np.uint32), ["id"], oiio.UINT
    if kind == "vector":
        return np.ascontiguousarray(array, np.float32), ["u", "v"], oiio.FLOAT
    names = {"rgb": ["R", "G", "B"], "rgba": ["R", "G", "B", "A"], "scalar": ["Y"]}[kind]
    return np.ascontiguousarray(array, np.float32), names, oiio.HALF if half else oiio.FLOAT


def _encoded_data(array: np.ndarray, kind: str, fmt: str) -> tuple[np.ndarray, list[str]]:
    """sRGB-encoded float 0..1, as the viewer shows it."""
    from imgfx import fields

    if kind in ("vector", "labels"):
        array, kind = fields.visualize(array), "rgb"
    if kind == "scalar":
        grey = np.clip(array, 0, 1).astype(np.float32, copy=False)
        return color.linear_to_srgb(grey, out=grey), ["Y"]
    keep_alpha = kind == "rgba" and fmt != "jpeg"
    h, w = array.shape[:2]
    out = np.empty((h, w, 4 if keep_alpha else 3), np.float32)
    for y in range(0, h, STRIP_ROWS):
        src = array[y:y + STRIP_ROWS].astype(np.float32, copy=False)
        dst = out[y:y + STRIP_ROWS]
        rgb = src[..., :3]
        if keep_alpha:
            a = src[..., 3:4]
            rgb = np.divide(rgb, a, out=np.zeros_like(rgb), where=a > 0)
            dst[..., 3] = np.clip(a[..., 0], 0, 1)
        dst[..., :3] = np.clip(color.linear_to_srgb_block(rgb), 0, 1)
    return out, ["R", "G", "B", "A"] if keep_alpha else ["R", "G", "B"]
