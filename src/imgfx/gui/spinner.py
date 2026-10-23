"""A small spinning arc that shows the preview is working.

It appears only when work lasts longer than SHOW_AFTER_MS, so quick slider updates
don't make it flicker, and hides as soon as the work is done.
"""

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

SHOW_AFTER_MS = 250
FRAME_MS = 40
SIZE = 16


class Spinner(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(SIZE, SIZE)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setToolTip("Working…")
        self._angle = 0
        self._frame = QTimer(self, interval=FRAME_MS)
        self._frame.timeout.connect(self._step)
        self._delay = QTimer(self, singleShot=True, interval=SHOW_AFTER_MS)
        self._delay.timeout.connect(self._appear)
        self._visible = False  # drawn; the widget keeps its place in the layout either way

    @property
    def spinning(self) -> bool:
        return self._visible

    def set_busy(self, busy: bool) -> None:
        if busy:
            if not self._visible and not self._delay.isActive():
                self._delay.start()
        else:
            self._delay.stop()
            self._frame.stop()
            self._visible = False
            self.update()

    def _appear(self) -> None:
        self._visible = True
        self._frame.start()
        self.update()

    def _step(self) -> None:
        self._angle = (self._angle + 30) % 360
        self.update()

    def paintEvent(self, event):
        if not self._visible:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(self.palette().highlight().color(), 2.2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        r = QRectF(2, 2, SIZE - 4, SIZE - 4)
        # Qt angles are in 1/16 degree, counter-clockwise; spin clockwise.
        p.drawArc(r, int(-self._angle * 16), 270 * 16)
