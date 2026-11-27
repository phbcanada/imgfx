"""Fields: telling array types apart, resizing them, and showing them.

Arrays between stages are images (rgb, rgba), scalars (masks, depth, distances),
vectors (offsets in pixels) or labels (segment ids); see CLAUDE.md. Resizing keeps
each one's meaning: vector values are multiplied by the resize factor, so an offset
covers the same part of the image at every size, and labels are never interpolated.
"""

from __future__ import annotations

import numpy as np
import OpenImageIO as oiio


def data_type(arr: np.ndarray) -> str:
    """"rgb", "rgba", "scalar", "vector" or "labels" for a stage array, or a description
    of what it is instead (for error messages)."""
    if not isinstance(arr, np.ndarray):
        return type(arr).__name__
    if arr.ndim == 2:
        if np.issubdtype(arr.dtype, np.integer):
            return "labels"
        if np.issubdtype(arr.dtype, np.floating):
            return "scalar"
    elif arr.ndim == 3 and np.issubdtype(arr.dtype, np.floating):
        kind = {2: "vector", 3: "rgb", 4: "rgba"}.get(arr.shape[2])
        if kind:
            return kind
    return f"array {arr.shape} {arr.dtype}"


def accepts(declared: str, actual: str) -> bool:
    """Whether an input declared as `declared` (a data type, "image" or "any", or several
    joined by "|") takes `actual`."""
    if "|" in declared:
        return any(accepts(d, actual) for d in declared.split("|"))
    if declared == "any":
        return actual in ("rgb", "rgba", "scalar", "vector", "labels")
    if declared == "image":
        return actual in ("rgb", "rgba")
    return declared == actual


# How an array reaches an input that doesn't take its type as it is (see `conversion`).
ALPHA = "alpha"  # rgba into a scalar input: its alpha (coverage)
GREY = "grey"    # scalar into an image input: an opaque grey image, as the viewer shows it


def conversion(declared: str, actual: str) -> str | None:
    """How an array of type `actual` reaches an input declared as `declared`: "" when
    the input takes it as it is, ALPHA (an rgba image as a scalar: its alpha), GREY (a
    scalar as an image: opaque grey, the value sRGB-decoded as the viewer shows it),
    or None when it can't. An rgb image has no alpha, so it never becomes a scalar."""
    if accepts(declared, actual):
        return ""
    if actual == "rgba" and accepts(declared, "scalar"):
        return ALPHA
    if actual == "scalar" and (accepts(declared, "rgb") or accepts(declared, "rgba")):
        return GREY
    return None


def convert(arr: np.ndarray, declared: str) -> np.ndarray:
    """`arr` in a form an input declared as `declared` takes (see `conversion`);
    unchanged if it takes it as it is, or if no conversion applies."""
    how = conversion(declared, data_type(arr))
    if how == ALPHA:
        return np.ascontiguousarray(arr[..., 3])
    if how == GREY:
        g = _srgb_decode(arr)
        channels = 3 if accepts(declared, "rgb") else 4
        out = np.ones((*arr.shape, channels), np.float32)
        out[..., :3] = g[..., None]
        return out
    return arr


# --- resizing ------------------------------------------------------------------

def _oiio_resize(arr: np.ndarray, width: int, height: int, filtername: str) -> np.ndarray:
    nch = 1 if arr.ndim == 2 else arr.shape[2]
    src = oiio.ImageBuf(np.ascontiguousarray(arr, dtype=np.float32))
    dst = oiio.ImageBufAlgo.resize(src, filtername=filtername, roi=oiio.ROI(0, width, 0, height, 0, 1, 0, nch))
    if dst.has_error:
        raise RuntimeError(f"Resize failed: {dst.geterror()}")
    out = dst.get_pixels(oiio.FLOAT)
    if arr.ndim == 2:
        out = out[..., 0]
    return np.ascontiguousarray(out)


def resize(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize a stage array to width × height, keeping what its values mean.

    Images: Lanczos, in linear light. Scalars and vectors: Lanczos when shrinking,
    bilinear when enlarging (no ringing, so a 0..1 mask stays in 0..1). Vectors are
    also multiplied by the resize factor along each axis. Labels: nearest neighbour.
    """
    h, w = arr.shape[:2]
    if (w, h) == (width, height):
        return arr
    kind = data_type(arr)
    if kind == "labels":
        ys = np.minimum(((np.arange(height) + 0.5) * h / height).astype(np.intp), h - 1)
        xs = np.minimum(((np.arange(width) + 0.5) * w / width).astype(np.intp), w - 1)
        return np.ascontiguousarray(arr[ys[:, None], xs[None, :]])
    shrinking = width * height < w * h
    filtername = "lanczos3" if kind in ("rgb", "rgba") or shrinking else "triangle"
    out = _oiio_resize(arr, width, height, filtername)
    if kind == "vector":
        out[..., 0] *= np.float32(width / w)
        out[..., 1] *= np.float32(height / h)
    return out


# --- showing fields --------------------------------------------------------------

def _hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Hue in 0..1 (wrapping), saturation and value in 0..1 -> rgb (sRGB-encoded)."""
    k = (np.stack([np.full_like(h, 5), np.full_like(h, 3), np.full_like(h, 1)], axis=-1) + h[..., None] * 6) % 6
    return v[..., None] - v[..., None] * s[..., None] * np.clip(np.minimum(k, 4 - k), 0, 1)


def _srgb_decode(x: np.ndarray) -> np.ndarray:
    from imgfx.color import srgb_to_linear
    return srgb_to_linear(x.astype(np.float32))


def visualize(arr: np.ndarray) -> np.ndarray:
    """A linear rgb picture of a stage array, for the viewer and thumbnails.

    Images are returned unchanged. Scalars: grey (0 black, 1 white; shown with the
    sRGB curve undone so 0.5 looks mid-grey). Vectors: hue = direction, brightness =
    length relative to the 99th-percentile length. Labels: a stable colour per id
    (0, no segment, is black).
    """
    kind = data_type(arr)
    if kind in ("rgb", "rgba"):
        return arr
    if kind == "scalar":
        g = _srgb_decode(np.clip(arr, 0, 1))
        return np.repeat(g[..., None], 3, axis=2)
    if kind == "vector":
        dx, dy = arr[..., 0], arr[..., 1]
        length = np.hypot(dx, dy)
        top = float(np.percentile(length, 99)) if length.size else 0.0
        value = np.clip(length / top, 0, 1) if top > 0 else np.zeros_like(length)
        hue = (np.arctan2(dy, dx) / (2 * np.pi)) % 1.0
        return _srgb_decode(_hsv_to_rgb(hue, np.ones_like(hue), value))
    if kind == "labels":
        ids = arr.astype(np.uint32)
        # Spread ids over hues with the golden ratio; vary brightness a little too.
        hue = (ids * np.float32(0.61803398875)) % 1.0
        value = np.where(ids == 0, 0.0, 0.65 + 0.35 * ((ids * np.uint32(2654435761)) % 97) / 96).astype(np.float32)
        return _srgb_decode(_hsv_to_rgb(hue.astype(np.float32), np.full(arr.shape, 0.7, np.float32), value))
    raise ValueError(f"cannot show {kind}")
