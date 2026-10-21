"""Conversion from linear float arrays to Qt images for display."""

import numpy as np
from PySide6.QtGui import QImage

from imgfx.io import to_display_u8


def to_qimage(linear: np.ndarray) -> QImage:
    """Linear premultiplied float -> sRGB QImage. Safe to call off the GUI thread."""
    rgba = to_display_u8(linear)
    h, w, _ = rgba.shape
    has_alpha = linear.ndim == 3 and linear.shape[2] == 4
    fmt = QImage.Format.Format_RGBA8888 if has_alpha else QImage.Format.Format_RGBX8888
    # copy() detaches the QImage from the NumPy buffer.
    return QImage(rgba.data, w, h, 4 * w, fmt).copy()
