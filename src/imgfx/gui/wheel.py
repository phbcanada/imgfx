"""Keep the mouse wheel for scrolling the settings, not for changing values.

Sliders never take the wheel (they are dragged); spin boxes and drop-downs take it
only once they have focus (clicked or tabbed to). Otherwise the wheel event goes on
to the enclosing scroll area, so scrolling past a control doesn't change it.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QAbstractScrollArea, QAbstractSlider, QApplication, QWidget


class _WheelGuard(QObject):
    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel and isinstance(obj, QWidget):
            if isinstance(obj, QAbstractSlider) or not obj.hasFocus():
                _forward(obj, event)
                event.accept()
                return True
        return False


def _forward(widget: QWidget, event: QWheelEvent) -> None:
    """Send the wheel event to the nearest scroll area around `widget` instead."""
    area = widget.parentWidget()
    while area is not None and not isinstance(area, QAbstractScrollArea):
        area = area.parentWidget()
    if area is None:
        return
    viewport = area.viewport()
    pos = viewport.mapFromGlobal(event.globalPosition())
    QApplication.sendEvent(viewport, QWheelEvent(
        pos, event.globalPosition(), event.pixelDelta(), event.angleDelta(), event.buttons(),
        event.modifiers(), event.phase(), event.inverted(), event.source()))


_guard: _WheelGuard | None = None


def guard(*widgets: QWidget) -> None:
    """Stop `widgets` taking wheel events meant for the scroll area around them."""
    global _guard
    if _guard is None:
        _guard = _WheelGuard()
    for w in widgets:
        if w.focusPolicy() == Qt.FocusPolicy.WheelFocus:
            w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        w.installEventFilter(_guard)
