"""A spinning arc over the centre of the result viewer, showing the preview is working.

It appears only when work lasts longer than SHOW_AFTER_MS, so quick slider updates
don't make it flicker, and hides as soon as the work is done.
"""

from PySide6.QtCore import QEvent, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

SHOW_AFTER_MS = 250
FRAME_MS = 40
SIZE = 48


class Spinner(QWidget):
    """With a parent, it floats over the parent's centre (and lets clicks through)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(SIZE, SIZE)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        if parent is not None:
            parent.installEventFilter(self)
            self._centre()
            self.show()  # drawn only while busy
        self._angle = 0
        self._frame = QTimer(self, interval=FRAME_MS)
        self._frame.timeout.connect(self._step)
        self._delay = QTimer(self, singleShot=True, interval=SHOW_AFTER_MS)
        self._delay.timeout.connect(self._appear)
        self._visible = False  # drawn; the widget keeps its place in the layout either way

    def _centre(self) -> None:
        parent = self.parentWidget()
        self.move((parent.width() - SIZE) // 2, (parent.height() - SIZE) // 2)
        self.raise_()

    def eventFilter(self, obj, event):
        if obj is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self._centre()
        return False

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
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 110))  # visible over light and dark images
        p.drawEllipse(QRectF(0, 0, SIZE, SIZE))
        pen = QPen(QColor(255, 255, 255, 230), SIZE / 12)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        inset = SIZE / 5
        r = QRectF(inset, inset, SIZE - 2 * inset, SIZE - 2 * inset)
        # Qt angles are in 1/16 degree, counter-clockwise; spin clockwise.
        p.drawArc(r, int(-self._angle * 16), 270 * 16)
