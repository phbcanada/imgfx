"""RGB histogram of the displayed result."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

_CHANNEL_COLORS = (QColor(210, 50, 50), QColor(50, 190, 60), QColor(60, 100, 235))
_BACKGROUND = QColor(30, 30, 30)
# Fraction of pixels at 0 or 255 in a channel that lights the clipping indicator.
CLIP_THRESHOLD = 1e-4


class HistogramWidget(QWidget):
    """Draws R, G and B additively (overlaps show as yellow, cyan, magenta, white).

    The vertical scale ignores the end bins, so clipped pixels don't flatten the
    rest; clipping is shown by the triangles in the top corners instead.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hist: np.ndarray | None = None
        self.setMinimumHeight(90)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(110)
        self.setToolTip("RGB histogram of the result as displayed (sRGB)")

    def set_histogram(self, hist: np.ndarray | None) -> None:
        self._hist = hist
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_BACKGROUND)
        p.drawRoundedRect(rect, 4, 4)
        if self._hist is None or self._hist.sum() == 0:
            p.end()
            return

        plot = rect.adjusted(4, 10, -4, -4)
        hist = self._hist.astype(np.float64)
        top = hist[:, 1:255].max() or hist.max()
        xs = plot.left() + (np.arange(256) + 0.5) / 256 * plot.width()

        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        for c in range(3):
            heights = np.minimum(hist[c] / top, 1.0) * plot.height()
            poly = QPolygonF([QPointF(plot.left(), plot.bottom())])
            poly += [QPointF(x, plot.bottom() - h) for x, h in zip(xs, heights)]
            poly.append(QPointF(plot.right(), plot.bottom()))
            path = QPainterPath()
            path.addPolygon(poly)
            p.fillPath(path, _CHANNEL_COLORS[c])
        p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

        totals = hist.sum(axis=1)
        for end, x0, direction in ((0, rect.left() + 3, 1), (255, rect.right() - 3, -1)):
            clipped = hist[:, end] / np.maximum(totals, 1) > CLIP_THRESHOLD
            r = sum(_CHANNEL_COLORS[c].red() for c in range(3) if clipped[c])
            g = sum(_CHANNEL_COLORS[c].green() for c in range(3) if clipped[c])
            b = sum(_CHANNEL_COLORS[c].blue() for c in range(3) if clipped[c])
            color = QColor(min(r, 255), min(g, 255), min(b, 255)) if clipped.any() else QColor(70, 70, 70)
            tri = QPolygonF([QPointF(x0, rect.top() + 3), QPointF(x0 + 8 * direction, rect.top() + 3),
                             QPointF(x0, rect.top() + 11)])
            p.setBrush(color)
            p.drawPolygon(tri)
        p.end()
