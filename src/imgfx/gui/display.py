"""Conversion from linear float arrays to Qt images (and histograms) for display."""

import numpy as np
from PySide6.QtGui import QImage

from imgfx.io import to_display_u8


def to_qimage(linear: np.ndarray) -> QImage:
    """Linear premultiplied float -> sRGB QImage. Safe to call off the GUI thread."""
    return _qimage(to_display_u8(linear), _has_alpha(linear))


def to_qimage_and_histogram(linear: np.ndarray) -> tuple[QImage, np.ndarray]:
    """Like `to_qimage`, plus the 3×256 histogram of the displayed sRGB 8-bit values.

    Fully transparent pixels are not counted. Safe to call off the GUI thread.
    """
    rgba = to_display_u8(linear)
    return _qimage(rgba, _has_alpha(linear)), histogram(rgba)


def histogram(rgba: np.ndarray) -> np.ndarray:
    """Per-channel counts (3×256, int64) of an 8-bit RGBA image, ignoring alpha = 0."""
    visible = rgba[..., 3] > 0
    pixels = rgba[visible][:, :3] if not visible.all() else rgba[..., :3].reshape(-1, 3)
    return np.stack([np.bincount(pixels[:, c], minlength=256) for c in range(3)])


def _has_alpha(linear: np.ndarray) -> bool:
    return linear.ndim == 3 and linear.shape[2] == 4


def _qimage(rgba: np.ndarray, has_alpha: bool) -> QImage:
    h, w, _ = rgba.shape
    fmt = QImage.Format.Format_RGBA8888 if has_alpha else QImage.Format.Format_RGBX8888
    # copy() detaches the QImage from the NumPy buffer.
    return QImage(rgba.data, w, h, 4 * w, fmt).copy()
