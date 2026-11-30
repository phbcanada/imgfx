"""Zoomable, pannable image viewer."""

import math

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap, QTransform
from PySide6.QtWidgets import QFrame, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView


def _checker_brush(size: int = 8) -> QBrush:
    pm = QPixmap(2 * size, 2 * size)
    pm.fill(QColor(90, 90, 90))
    p = QPainter(pm)
    p.fillRect(0, 0, size, size, QColor(120, 120, 120))
    p.fillRect(size, size, size, size, QColor(120, 120, 120))
    p.end()
    return QBrush(pm)


class Viewer(QGraphicsView):
    """Shows one image. Scrolling or dragging pans; pinch or Ctrl/⌘-scroll zooms around
    the cursor. Double-click zooms to 100 % at the click, and again back to fit.
    Zoom stays between the fit size and 100 % (one proxy pixel per screen pixel); an
    image smaller than the view is shown at 100 %.

    In pick mode (`set_pick_mode`) the cursor is a crosshair and a click emits
    `picked(fx, fy, extend)` instead of panning: the position as fractions of the
    image's width and height, and whether Shift was held. With `drag`, dragging emits
    it continuously too, and positions off the image count (fractions below 0 or
    above 1), for placing points. `set_marker` draws a crosshair at a position.

    Zoom is reported as image pixels per physical screen pixel, so 100%
    means one proxy pixel per device pixel on HiDPI screens too.
    """

    zoom_changed = Signal(float)
    picked = Signal(float, float, bool)

    MAX_ZOOM = 1.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = QGraphicsPixmapItem()
        self._scene.addItem(self._item)
        self._fit_mode = True
        self._checker = _checker_brush()
        self._picking = False
        self._pick_drag = False
        self._marker: tuple[float, float] | None = None

        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        # The checkerboard is drawn in viewport coordinates, so repaint everything.
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setBackgroundBrush(QColor(38, 38, 38))
        self.setFrameShape(QFrame.Shape.NoFrame)

    # --- content ---

    def set_image(self, image: QImage, keep_view: bool = False) -> None:
        self._item.setPixmap(QPixmap.fromImage(image))
        self._scene.setSceneRect(QRectF(self._item.pixmap().rect()))
        if keep_view and not self._fit_mode:
            self._update_zoom()
        else:
            self.fit()

    def clear(self) -> None:
        self._item.setPixmap(QPixmap())
        self.viewport().update()

    def has_image(self) -> bool:
        return not self._item.pixmap().isNull()

    # --- zoom ---

    def zoom(self) -> float:
        return self.transform().m11() * self.devicePixelRatioF()

    def fit_zoom(self) -> float:
        """The zoom that shows the whole image, at most MAX_ZOOM: the lowest zoom."""
        size = self._item.pixmap().size()
        if size.isEmpty():
            return self.MAX_ZOOM
        port = self.viewport().rect()
        z = min(port.width() / size.width(), port.height() / size.height()) * self.devicePixelRatioF()
        return min(self.MAX_ZOOM, z)

    def _set_zoom(self, z: float) -> None:
        s = z / self.devicePixelRatioF()
        self.setTransform(QTransform.fromScale(s, s))

    def fit(self) -> None:
        self._fit_mode = True
        if self.has_image():
            self._set_zoom(self.fit_zoom())
            self.centerOn(self._item)
            self._update_zoom()

    def actual_pixels(self, at: QPointF | None = None) -> None:
        """100 %, keeping the image point under view position `at` (else the centre) in place."""
        if not self.has_image():
            return
        self._zoom_by(self.MAX_ZOOM / self.zoom(), at if at is not None else QPointF(self.viewport().rect().center()))

    def zoom_step(self, direction: int) -> None:
        """Zoom in (+1) or out (-1) to the next multiple of 10 %, within fit and 100 %,
        around the mouse when it is over the view, else around the centre."""
        if not self.has_image():
            return
        current = self.zoom() * 100
        target = (math.floor(current / 10 + 1e-6) + 1) * 10 if direction > 0 else (math.ceil(current / 10 - 1e-6) - 1) * 10
        pos = self.mapFromGlobal(self.cursor().pos())
        at = QPointF(pos) if self.viewport().rect().contains(pos) else QPointF(self.viewport().rect().center())
        self._zoom_by(max(target, 1) / current, at)

    def _zoom_by(self, factor: float, at: QPointF | None = None) -> None:
        """Zoom by `factor` around view position `at` (default: the mouse), between the
        fit size and MAX_ZOOM. Reaching the fit size returns to fit mode."""
        if not self.has_image() or factor <= 0:
            return
        current, low = self.zoom(), self.fit_zoom()
        target = min(max(current * factor, low), self.MAX_ZOOM)
        if target <= low + 1e-6:
            self.fit()
            return
        self._fit_mode = False
        if at is None:
            at = QPointF(self.mapFromGlobal(self.cursor().pos()))
        before = self.mapToScene(at.toPoint())
        self._set_zoom(target)
        centre = self.mapToScene(self.viewport().rect().center())
        self.centerOn(centre + before - self.mapToScene(at.toPoint()))
        self._update_zoom()

    def _update_zoom(self) -> None:
        # Smooth when shrinking; show crisp pixels when magnifying.
        smooth = self.zoom() < 1.0
        mode = Qt.TransformationMode.SmoothTransformation if smooth else Qt.TransformationMode.FastTransformation
        self._item.setTransformationMode(mode)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)
        self.zoom_changed.emit(self.zoom())

    # --- picking ---

    def set_pick_mode(self, on: bool, drag: bool = False) -> None:
        self._picking = on
        self._pick_drag = on and drag
        self.setDragMode(QGraphicsView.DragMode.NoDrag if on else QGraphicsView.DragMode.ScrollHandDrag)
        if on:
            self.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.viewport().unsetCursor()  # the drag mode's hand again

    def is_picking(self) -> bool:
        return self._picking

    def image_fraction(self, view_pos, inside: bool = True) -> tuple[float, float] | None:
        """A viewport position as fractions of the image (0..1 inside it), or None off it
        (unless `inside` is False)."""
        if not self.has_image():
            return None
        p = self.mapToScene(view_pos)
        size = self._item.pixmap().size()
        fx, fy = p.x() / size.width(), p.y() / size.height()
        return (fx, fy) if not inside or 0 <= fx < 1 and 0 <= fy < 1 else None

    def set_marker(self, where: tuple[float, float] | None) -> None:
        """Draw a crosshair at `where` (fractions of the image), or none."""
        if where != self._marker:
            self._marker = where
            self.viewport().update()

    def _emit_pick(self, event) -> None:
        where = self.image_fraction(event.position().toPoint(), inside=not self._pick_drag)
        if where is not None:
            shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            self.picked.emit(where[0], where[1], shift)

    def mouseDoubleClickEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self._picking:
            self.mousePressEvent(event)  # picking: a second click picks again
            return
        if self.zoom() < self.MAX_ZOOM - 1e-3:
            self.actual_pixels(event.position())
        else:
            self.fit()
        event.accept()

    def mousePressEvent(self, event):
        if self._picking and event.button() == Qt.MouseButton.LeftButton:
            self._emit_pick(event)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._pick_drag and event.buttons() & Qt.MouseButton.LeftButton:
            self._emit_pick(event)
            event.accept()
            return
        super().mouseMoveEvent(event)

    # --- events ---

    def wheelEvent(self, event):
        if event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier):
            dy = event.angleDelta().y()
            if dy:
                self._zoom_by(1.0015 ** dy, event.position())  # about 1.2× per mouse-wheel notch
            event.accept()
        else:
            super().wheelEvent(event)  # pans (a no-op while the whole image fits)

    def viewportEvent(self, event):
        if event.type() == QEvent.Type.NativeGesture and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            self._zoom_by(1.0 + event.value(), event.position())
            return True
        return super().viewportEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit_mode:
            self.fit()

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if self._marker is None or not self.has_image():
            return
        size = self._item.pixmap().size()
        at = self.viewportTransform().map(QPointF(self._marker[0] * size.width(), self._marker[1] * size.height()))
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for colour, width in ((QColor(0, 0, 0, 170), 3.5), (QColor(255, 255, 255), 1.5)):
            painter.setPen(QPen(colour, width))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(at, 7, 7)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                painter.drawLine(QPointF(at.x() + 10 * dx, at.y() + 10 * dy), QPointF(at.x() + 16 * dx, at.y() + 16 * dy))
        painter.restore()

    def drawBackground(self, painter, rect):
        super().drawBackground(painter, rect)
        if not self.has_image() or not self._item.pixmap().hasAlphaChannel():
            return
        # Exact (fractional) bounds, so the checkerboard never peeks out at the edges.
        target = self.viewportTransform().mapRect(self._item.sceneBoundingRect())
        painter.save()
        painter.resetTransform()
        painter.fillRect(target, self._checker)
        painter.restore()
