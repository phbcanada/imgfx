"""Parameter panel built automatically from an algorithm's PARAMS.

Each parameter is one row: its name right-aligned in a column shared by the
panel, then its control. Numeric parameters with a min and max get a slider of a
fixed width with the value after it; double-clicking the slider resets it to its
default. A bool is a check box (clicking its name toggles it too). A range
is one slider with two thumbs (low and high), shown as "low – high".
Numeric parameters without bounds fall back to a spin box. A seed is a spin box
with a 🎲 button that picks a new random seed. A color is a swatch that opens a
color dialog, its hex code, and a ↺ button that resets it to the default.
An angle is a dial with an arrow (0° to the right, counter-clockwise positive, as
on screen); consecutive angles share a row, up to three. A point is two spin boxes
(x, y as fractions of the canvas), a ⌖ Pick button that places it by clicking or
dragging on the viewer, and ↺.
"""

import math
import random
from typing import Any

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPalette, QPen, QValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from imgfx.algorithms import SEED_MAX, Algorithm, ParamSpec
from imgfx.pipeline import REFERENCE_LONG_SIDE
from imgfx.gui import wheel

# Slider resolution for floats without a step.
_FLOAT_SLIDER_STEPS = 1000
# Angles side by side in one row, at most.
_DIALS_PER_ROW = 3
# Width of sliders (and the colour swatch), so they line up from row to row.
CONTROL_WIDTH = 150
# The name column: as wide as the longest name, at most this; longer names wrap.
_LABEL_MAX_WIDTH = 140


def align_names(labels) -> None:
    """Give these name labels one width: the longest name's, at most _LABEL_MAX_WIDTH."""
    labels = list(labels)
    if labels:
        width = min(_LABEL_MAX_WIDTH, max(label.natural_width() for label in labels))
        for label in labels:
            label.setFixedWidth(width)


class NameLabel(QLabel):
    """A parameter's name, right-aligned beside its control; `clicked` on a press."""

    clicked = Signal()

    def __init__(self, text: str, parent=None):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.setWordWrap(True)

    def natural_width(self) -> int:
        return self.fontMetrics().horizontalAdvance(self.text()) + 2

    def mousePressEvent(self, event):
        self.clicked.emit()
        super().mousePressEvent(event)


def _hex(rgb) -> str:
    return "#" + "".join(f"{round(c * 255):02x}" for c in rgb)


_MAX_TICKS = 10  # integer sliders with at most this many steps get tick marks


def _track_marks(p: QPainter, widget: QWidget, xs, y: float, half: float, width: float, alpha: float,
                 knob: QPointF | None = None, knob_r: float = 0.0) -> None:
    """Short lines across a slider's track (centred on height `y`) at `xs`, reaching
    `half` above and below it; with `knob`, left out under a knob of radius `knob_r`
    centred there (drawn already)."""
    color = QColor(widget.palette().color(QPalette.ColorRole.WindowText))
    color.setAlphaF(alpha)
    half = min(half, y - 1, widget.height() - y - 1)
    p.save()
    if knob is not None:
        outside, hole = QPainterPath(), QPainterPath()
        outside.addRect(QRectF(widget.rect()))
        hole.addEllipse(knob, knob_r, knob_r)
        p.setClipPath(outside.subtracted(hole))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(color)
    for x in xs:
        left = round(x - width / 2)
        p.drawRect(QRectF(left, y - half, width, 2 * half))
    p.restore()


def _zero_mark(p: QPainter, widget: QWidget, x: float, y: float,
               knob: QPointF | None = None, knob_r: float = 0.0) -> None:
    """The mark across a slider's track where the value is 0."""
    _track_marks(p, widget, [x], y, _ZERO_HALF, 2.0, 0.85, knob, knob_r)


_ZERO_HALF = 8.0  # the zero mark reaches this far above and below the track
_TICK_HALF = 5.0  # tick marks: shorter, thinner and lighter than the zero mark


class _Clamping:
    """Spin box behaviour: a number typed beyond the bounds is kept while typing and
    clamped on Enter or focus out. Qt's own spin boxes silently drop a keystroke that
    leaves the range, so with bounds of −0.5 to 1.5 typing "-1" left "-"."""

    def _number(self, text: str) -> float | None:
        t = text.strip()
        t = t.removeprefix(self.prefix()).removesuffix(self.suffix().strip()).strip()
        t = t.replace(self.locale().groupSeparator(), "").replace(self.locale().decimalPoint(), ".")
        try:
            return float(t)
        except ValueError:
            return None

    def _clamp(self, v: float) -> float:
        return min(max(v, self.minimum()), self.maximum())

    def validate(self, text, pos):
        result = super().validate(text, pos)
        state = result[0] if isinstance(result, tuple) else result
        if state == QValidator.State.Invalid and self._number(text) is not None:
            return (QValidator.State.Intermediate, text, pos)
        return result

    def fixup(self, text):
        v = self._number(text)
        return text if v is None else self.textFromValue(self._clamp(v))

    def valueFromText(self, text):
        v = self._number(text)
        return super().valueFromText(text) if v is None else type(self.value())(self._clamp(v))


class ClampingDoubleSpinBox(_Clamping, QDoubleSpinBox):
    pass


class ClampingSpinBox(_Clamping, QSpinBox):
    def valueFromText(self, text):
        v = self._number(text)
        return super().valueFromText(text) if v is None else int(round(self._clamp(v)))


class _ResetSlider(QSlider):
    """A horizontal slider; double-click emits `double_clicked` (reset). With `zero`
    set (the position of the value 0, for bounds on both sides of it) it marks 0; with
    `ticks` it marks every position (the styles' own ticks are faint dots on macOS)."""

    double_clicked = Signal()

    def __init__(self, orientation, parent=None):
        super().__init__(orientation, parent)
        self.zero: int | None = None
        self.ticks = False

    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit()
        event.accept()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.zero is None and not self.ticks:
            return
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        style = self.style()
        groove = style.subControlRect(QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderGroove, self)
        handle = style.subControlRect(QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, self)
        span = groove.width() - handle.width()

        def x_of(value: int) -> float:
            return groove.left() + handle.width() / 2 + QStyle.sliderPositionFromValue(
                self.minimum(), self.maximum(), value, span)

        y = groove.center().y() + 0.5
        knob, knob_r = QPointF(x_of(self.value()), y), min(handle.width(), handle.height()) / 2
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.ticks:
            xs = [x_of(v) for v in range(self.minimum(), self.maximum() + 1) if v != self.zero]
            _track_marks(p, self, xs, y, _TICK_HALF, 1.0, 0.45, knob, knob_r)
        if self.zero is not None:
            _zero_mark(p, self, x_of(self.zero), y, knob, knob_r)
        p.end()


class RangeSlider(QWidget):
    """A horizontal slider with two thumbs on positions 0..maximum, low never above high.

    Drag a thumb, or press on the track to move the nearer thumb there; when both sit
    on the same position, the drag's direction picks which one moves. Double-click
    emits `double_clicked` (reset). Arrow keys move the thumb last used."""

    values_changed = Signal(int, int)
    double_clicked = Signal()

    _R = 7  # thumb radius

    def __init__(self, maximum: int = 100, parent=None):
        super().__init__(parent)
        self._max = max(1, maximum)
        self._lo, self._hi = 0, self._max
        self._active: int | None = None   # 0 low, 1 high, while dragging
        self._last = 1                     # thumb the keys move
        self._press_x: float | None = None
        self.zero: int | None = None       # position of the value 0, marked when set
        self.setMinimumHeight(2 * self._R + 6)  # room for the zero mark too
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def values(self) -> tuple[int, int]:
        return self._lo, self._hi

    def set_values(self, lo: int, hi: int) -> None:
        """Set both thumbs without emitting `values_changed`."""
        lo, hi = sorted((min(max(int(lo), 0), self._max), min(max(int(hi), 0), self._max)))
        if (lo, hi) != (self._lo, self._hi):
            self._lo, self._hi = lo, hi
            self.update()

    # geometry
    def _span(self) -> tuple[float, float]:
        return self._R + 1.0, self.width() - self._R - 1.0

    def _x(self, pos: int) -> float:
        a, b = self._span()
        return a + (b - a) * pos / self._max

    def _pos(self, x: float) -> int:
        a, b = self._span()
        return min(max(round((x - a) / max(b - a, 1) * self._max), 0), self._max)

    def _move(self, which: int, pos: int) -> None:
        lo, hi = (min(pos, self._hi), self._hi) if which == 0 else (self._lo, max(pos, self._lo))
        if (lo, hi) != (self._lo, self._hi):
            self._lo, self._hi = lo, hi
            self.update()
            self.values_changed.emit(lo, hi)

    # events
    def mousePressEvent(self, event):
        x = event.position().x()
        self._press_x = x
        dl, dh = abs(x - self._x(self._lo)), abs(x - self._x(self._hi))
        if self._lo == self._hi and abs(dl) <= self._R:
            self._active = None            # decided by the drag's direction
        else:
            self._active = 0 if dl < dh or (dl == dh and x < self._x(self._lo)) else 1
            self._last = self._active
            self._move(self._active, self._pos(x))
        event.accept()

    def mouseMoveEvent(self, event):
        x = event.position().x()
        if self._active is None and self._press_x is not None:
            if abs(x - self._press_x) < 2:
                return
            self._active = 0 if x < self._press_x else 1
            self._last = self._active
        if self._active is not None:
            self._move(self._active, self._pos(x))
        event.accept()

    def mouseReleaseEvent(self, event):
        self._active, self._press_x = None, None
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit()
        event.accept()

    def keyPressEvent(self, event):
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Down: -1, Qt.Key.Key_Right: 1, Qt.Key.Key_Up: 1}.get(event.key())
        if step is None:
            return super().keyPressEvent(event)
        self._move(self._last, (self._lo, self._hi)[self._last] + step)
        event.accept()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        y = self.height() / 2
        a, b = self._span()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(pal.color(QPalette.ColorRole.Mid))
        p.drawRoundedRect(QRectF(a, y - 2, b - a, 4), 2, 2)
        x0, x1 = self._x(self._lo), self._x(self._hi)
        p.setBrush(pal.color(QPalette.ColorRole.Highlight))
        p.drawRoundedRect(QRectF(x0, y - 2, max(x1 - x0, 0), 4), 2, 2)
        if self.zero is not None:  # across the track, under the thumbs
            _zero_mark(p, self, self._x(self.zero), y)
        p.setPen(pal.color(QPalette.ColorRole.Dark))
        p.setBrush(pal.color(QPalette.ColorRole.Button))
        for x in (x0, x1):
            p.drawEllipse(QPointF(x, y), self._R, self._R)
        p.end()


class AngleDial(QWidget):
    """A round dial with an arrow pointing at an angle in degrees: 0° to the right,
    counter-clockwise positive (as on screen, y up). Press or drag anywhere on it to
    point the arrow there (Shift: whole multiples of 15°); arrow keys step it.
    Bounds that span less than a full turn are drawn as the dial's lit part, and the
    arrow stops at their ends. Double-click emits `double_clicked` (reset)."""

    value_changed = Signal(float)
    double_clicked = Signal()

    SIZE = 64

    def __init__(self, lo: float = -180.0, hi: float = 180.0, step: float = 1.0, parent=None):
        super().__init__(parent)
        self._lo, self._hi, self._step = float(lo), float(hi), float(step or 1.0)
        self._value = 0.0
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    @property
    def full_turn(self) -> bool:
        return self._hi - self._lo >= 360.0 - 1e-9

    def value(self) -> float:
        return self._value

    def set_value(self, value: float) -> None:
        """Point the arrow without emitting `value_changed`."""
        if value != self._value:
            self._value = float(value)
            self.update()

    def fit(self, angle: float) -> float:
        """`angle` (any number of degrees) within the bounds: wrapped round a full turn,
        else the nearest end of the arc it is outside."""
        if self.full_turn:
            v = self._lo + (angle - self._lo) % 360.0
            return self._hi if abs(v - self._lo) < 1e-9 and angle > self._lo + 180 else v
        mid = (self._lo + self._hi) / 2
        v = mid + (angle - mid + 180.0) % 360.0 - 180.0  # nearest turn to the arc's middle
        return min(max(v, self._lo), self._hi)

    def _set(self, value: float) -> None:
        value = self.fit(value)
        if abs(value - self._value) > 1e-9:
            self._value = value
            self.update()
            self.value_changed.emit(value)

    def _angle_at(self, pos: QPointF, coarse: bool) -> float | None:
        dx, dy = pos.x() - self.width() / 2, self.height() / 2 - pos.y()
        if math.hypot(dx, dy) < 3:
            return None  # too near the centre to have a direction
        a = math.degrees(math.atan2(dy, dx))
        q = 15.0 if coarse else self._step
        return round(a / q) * q

    def mousePressEvent(self, event):
        self._drag(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._drag(event)

    def _drag(self, event):
        a = self._angle_at(event.position(), bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
        if a is not None:
            self._set(a)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit()
        event.accept()

    def keyPressEvent(self, event):
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Down: -1, Qt.Key.Key_Right: 1, Qt.Key.Key_Up: 1}.get(event.key())
        if step is None:
            return super().keyPressEvent(event)
        v = self._value + step * self._step
        if not self.full_turn:
            v = min(max(v, self._lo), self._hi)
        self._set(v)
        event.accept()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.palette()
        c = QPointF(self.width() / 2, self.height() / 2)
        r = self.SIZE / 2 - 3
        ring = QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)
        mid, hi = pal.color(QPalette.ColorRole.Mid), pal.color(QPalette.ColorRole.Highlight)
        # Face, with the reachable arc lit when the bounds are part of a turn.
        p.setPen(QPen(mid, 1))
        p.setBrush(pal.color(QPalette.ColorRole.Base))
        p.drawEllipse(ring)
        if not self.full_turn:
            arc = QColor(hi)
            arc.setAlpha(60)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(arc)
            p.drawPie(ring, round(self._lo * 16), round((self._hi - self._lo) * 16))
        # Ticks every 45°, longer at the quarters.
        p.setPen(QPen(mid, 1))
        for k in range(8):
            a = math.radians(45 * k)
            inner = r - (6 if k % 2 == 0 else 3)
            p.drawLine(QPointF(c.x() + inner * math.cos(a), c.y() - inner * math.sin(a)),
                       QPointF(c.x() + r * math.cos(a), c.y() - r * math.sin(a)))
        # The arrow.
        a = math.radians(self._value)
        ux, uy = math.cos(a), -math.sin(a)
        tip = QPointF(c.x() + (r - 2) * ux, c.y() + (r - 2) * uy)
        p.setPen(QPen(hi, 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(c, QPointF(c.x() + (r - 9) * ux, c.y() + (r - 9) * uy))
        head = QPainterPath(tip)
        for side in (1, -1):
            head.lineTo(QPointF(tip.x() - 9 * ux - side * 4.5 * uy, tip.y() - 9 * uy + side * 4.5 * ux))
        head.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(hi)
        p.drawPath(head)
        p.drawEllipse(c, 2.5, 2.5)
        if self.hasFocus():
            p.setPen(QPen(hi, 1, Qt.PenStyle.DotLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(ring.adjusted(-2, -2, 2, 2))
        p.end()


class _ParamEditor(QWidget):
    """One parameter's controls. Emits `changed(value)` with the coerced value."""

    changed = Signal(object)
    # The same with the parameter's name, so the panel connects signal to signal: a
    # lambda capturing the panel would make a reference cycle, and Python may then free
    # these widgets from whichever thread runs the cycle collector (a preview worker),
    # which corrupts Qt's memory.
    named_changed = Signal(str, object)
    pick_toggled = Signal(str, bool)   # a point's ⌖ Pick button: name, on

    def __init__(self, spec: ParamSpec, default: Any = None, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.default = spec.default if default is None else default  # may depend on the input
        self._slider: _ResetSlider | None = None
        self._range: RangeSlider | None = None
        self._value_label: QLabel | None = None
        self._spin: QSpinBox | QDoubleSpinBox | None = None
        self._check: QCheckBox | None = None
        self._combo: QComboBox | None = None
        self._swatch: QToolButton | None = None
        self._color: tuple[float, float, float] | None = None
        self._dial: AngleDial | None = None
        self._xy: tuple[QDoubleSpinBox, QDoubleSpinBox] | None = None
        self._pick: QToolButton | None = None
        self.label: NameLabel | None = None   # the name column; None for angles

        self.changed.connect(self._emit_named)

        if spec.type == "angle":
            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(2)
            self._build_dial(layout)
            return

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        self.label = NameLabel(spec.display_label)
        row.addWidget(self.label)
        layout = row   # controls follow the name on the same line

        if spec.type == "bool":
            self._check = QCheckBox()
            self._check.toggled.connect(lambda v: self.changed.emit(bool(v)))
            self.label.clicked.connect(self._check.toggle)
            layout.addWidget(self._check)
        elif spec.type == "seed":
            self._spin = QSpinBox()
            self._spin.setRange(0, SEED_MAX)
            self._spin.setKeyboardTracking(False)
            self._spin.valueChanged.connect(lambda v: self.changed.emit(int(v)))
            dice = QToolButton()
            dice.setText("🎲")
            dice.setToolTip("Pick a new random seed")
            dice.clicked.connect(lambda: self._spin.setValue(random.randint(0, SEED_MAX)))
            self._spin.setFixedWidth(CONTROL_WIDTH - dice.sizeHint().width() - row.spacing())
            row.addWidget(self._spin)
            row.addWidget(dice)
        elif spec.type == "color":
            self._value_label = QLabel()
            self._swatch = QToolButton()
            self._swatch.setFixedWidth(CONTROL_WIDTH)
            self._swatch.setToolTip("Pick a color")
            self._swatch.setMinimumHeight(22)
            self._swatch.clicked.connect(self._open_dialog)
            reset = QToolButton()
            reset.setText("↺")
            reset.setToolTip(f"Reset to {_hex(self.default)}")
            reset.clicked.connect(self.reset)
            row.addWidget(self._swatch)
            row.addWidget(self._value_label)
            row.addWidget(reset)
        elif spec.type == "point":
            spins = []
            for axis in ("x", "y"):
                spin = ClampingDoubleSpinBox()
                spin.setRange(spec.min, spec.max)
                spin.setDecimals(3)
                spin.setSingleStep(spec.step or 0.01)
                spin.setKeyboardTracking(False)
                spin.setToolTip(f"{axis}: a fraction of the canvas {'width, from the left' if axis == 'x' else 'height, from the top'}")
                spin.valueChanged.connect(self._from_spins)
                row.addWidget(QLabel(axis))
                row.addWidget(spin)
                spins.append(spin)
            self._xy = (spins[0], spins[1])
            self._pick = QToolButton()
            self._pick.setText("⌖ Pick")
            self._pick.setCheckable(True)
            self._pick.setToolTip("Click or drag on the result to place it; Esc ends")
            self._pick.toggled.connect(self._emit_pick)
            reset = QToolButton()
            reset.setText("↺")
            reset.setToolTip(f"Reset to {self._format_point(self.default)}")
            reset.clicked.connect(self.reset)
            row.addWidget(self._pick)
            row.addWidget(reset)
        elif spec.type == "enum":
            self._combo = QComboBox()
            self._combo.addItems(spec.options)
            self._combo.setMinimumWidth(CONTROL_WIDTH)
            self._combo.currentTextChanged.connect(lambda v: self.changed.emit(v))
            layout.addWidget(self._combo)
        elif spec.type == "range":
            self._value_label = QLabel()
            self._range = RangeSlider(self._slider_steps())
            self._range.setFixedWidth(CONTROL_WIDTH)
            self._range.zero = self._zero_position()
            self._range.setToolTip(f"Double-click to reset to {self._format_range(self.default)}")
            self._range.values_changed.connect(self._from_range)
            self._range.double_clicked.connect(self.reset)
            layout.addWidget(self._range)
            layout.addWidget(self._value_label)
        elif spec.min is not None and spec.max is not None:
            self._value_label = QLabel()
            self._slider = _ResetSlider(Qt.Orientation.Horizontal)
            self._slider.setFixedWidth(CONTROL_WIDTH)
            self._slider.setRange(0, self._slider_steps())
            if spec.type == "int" and self._slider_steps() <= _MAX_TICKS:
                # Few positions: tick marks show them (and that the slider is live at its minimum).
                self._slider.ticks = True
            self._slider.zero = self._zero_position()
            self._slider.setToolTip(f"Double-click to reset to {self._format(self.default)}")
            self._slider.valueChanged.connect(self._from_slider)
            self._slider.double_clicked.connect(self.reset)
            layout.addWidget(self._slider)
            layout.addWidget(self._value_label)
        else:
            self._spin = self._make_spin()
            self._spin.setMinimumWidth(CONTROL_WIDTH)
            layout.addWidget(self._spin)
        row.addStretch(1)
        wheel.guard(*(w for w in (self._slider, self._spin, self._combo, *(self._xy or ())) if w is not None))

    def _build_dial(self, layout: QVBoxLayout) -> None:
        """An angle: its label, the dial and the value, centred in a narrow column."""
        spec = self.spec
        name = QLabel(spec.display_label)
        name.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        name.setWordWrap(True)
        self._dial = AngleDial(spec.min, spec.max, spec.step or 1.0)
        self._dial.setToolTip(f"Drag to turn; Shift snaps to 15°; double-click resets to {self._format_angle(self.default)}")
        self._dial.value_changed.connect(self._from_dial)
        self._dial.double_clicked.connect(self.reset)
        self._value_label = QLabel()
        self._value_label.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(name)
        layout.addWidget(self._dial, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addWidget(self._value_label)

    def _emit_named(self, value) -> None:
        self.named_changed.emit(self.spec.name, value)

    def _emit_pick(self, on: bool) -> None:
        self.pick_toggled.emit(self.spec.name, on)

    def _format_angle(self, value: float) -> str:
        d = self._decimals() if self.spec.step and self.spec.step < 1 else 0
        sign = "+" if self.spec.min < 0 and value > 0 else ""
        return f"{sign}{value:.{d}f}°"

    @staticmethod
    def _format_point(value) -> str:
        return f"{value[0]:.2f}, {value[1]:.2f}"

    def _from_dial(self, value: float) -> None:
        value = self.spec.coerce(value)
        self._value_label.setText(self._format_angle(value))
        self.changed.emit(value)

    def _from_spins(self) -> None:
        value = self.spec.coerce((self._xy[0].value(), self._xy[1].value()))
        self.changed.emit(value)

    def set_picking(self, on: bool) -> None:
        """Show a point's Pick button as on or off without emitting `pick_toggled`."""
        if self._pick is not None:
            with QSignalBlocker(self._pick):
                self._pick.setChecked(on)

    # --- numeric helpers ---

    def _unit(self) -> float:
        """Value change per slider position."""
        if self.spec.type == "int":
            return float(self.spec.step or 1)
        if self.spec.step:
            return self.spec.step
        return (self.spec.max - self.spec.min) / _FLOAT_SLIDER_STEPS

    def _zero_position(self) -> int | None:
        """The slider position of 0 when the bounds lie on both sides of it, else None."""
        if self.spec.min < 0 < self.spec.max:
            return round(-self.spec.min / self._unit())
        return None

    def _slider_steps(self) -> int:
        return max(1, round((self.spec.max - self.spec.min) / self._unit()))

    def _decimals(self) -> int:
        if self.spec.type == "int":
            return 0
        return min(4, max(0, -math.floor(math.log10(self._unit()) + 1e-9)))

    def _format(self, value: float) -> str:
        sign = "+" if self.spec.min is not None and self.spec.min < 0 and value > 0 else ""
        suffix = " px" if self.spec.spatial else ""
        return f"{sign}{value:.{self._decimals()}f}{suffix}"

    def _format_range(self, value) -> str:
        return f"{self._format(value[0]).removesuffix(' px')} – {self._format(value[1])}"

    def _make_spin(self) -> QSpinBox | QDoubleSpinBox:
        if self.spec.type == "float":
            spin = ClampingDoubleSpinBox()
            spin.setDecimals(4)
            spin.setSingleStep(self.spec.step or 0.1)
        else:
            spin = ClampingSpinBox()
            spin.setSingleStep(int(self.spec.step or 1))
        spin.setRange(self.spec.min if self.spec.min is not None else -1e9,
                      self.spec.max if self.spec.max is not None else 1e9)
        spin.setSuffix(" px" if self.spec.spatial else "")
        spin.setKeyboardTracking(False)  # typing a number emits once, on Enter or focus out
        spin.valueChanged.connect(lambda v: self.changed.emit(self.spec.coerce(v)))
        return spin

    # --- value plumbing ---

    def set_value(self, value: Any) -> None:
        """Show a value without emitting `changed`."""
        value = self.spec.coerce(value)
        if self._dial is not None:
            self._dial.set_value(value)
            self._value_label.setText(self._format_angle(value))
        elif self._xy is not None:
            for spin, v in zip(self._xy, value):
                with QSignalBlocker(spin):
                    spin.setValue(v)
        elif self._swatch is not None:
            self._color = value
            self._value_label.setText(_hex(value))
            self._swatch.setStyleSheet(f"QToolButton {{ background-color: {_hex(value)}; }}")
        elif self._range is not None:
            self._range.set_values(*(round((v - self.spec.min) / self._unit()) for v in value))
            self._value_label.setText(self._format_range(value))
        elif self._slider is not None:
            with QSignalBlocker(self._slider):
                self._slider.setValue(round((value - self.spec.min) / self._unit()))
            self._value_label.setText(self._format(value))
        elif self._spin is not None:
            with QSignalBlocker(self._spin):
                self._spin.setValue(value)
        elif self._check is not None:
            with QSignalBlocker(self._check):
                self._check.setChecked(value)
        elif self._combo is not None:
            with QSignalBlocker(self._combo):
                self._combo.setCurrentText(value)

    def reset(self) -> None:
        self.set_value(self.default)
        self.changed.emit(self.default)

    def _open_dialog(self) -> None:
        picked = QColorDialog.getColor(QColor(_hex(self._color)), self, self.spec.display_label)
        if picked.isValid():
            self.pick(picked)

    def pick(self, qcolor: QColor) -> None:
        """Take a color chosen in the dialog (sRGB-encoded, as stored)."""
        value = self.spec.coerce((qcolor.redF(), qcolor.greenF(), qcolor.blueF()))
        self.set_value(value)
        self.changed.emit(value)

    def _from_range(self, lo: int, hi: int) -> None:
        value = self.spec.coerce((self.spec.min + lo * self._unit(), self.spec.min + hi * self._unit()))
        self._value_label.setText(self._format_range(value))
        self.changed.emit(value)

    def _from_slider(self, pos: int) -> None:
        value = self.spec.coerce(self.spec.min + pos * self._unit())
        self._value_label.setText(self._format(value))
        self.changed.emit(value)


class ParamPanel(QWidget):
    """Stack of editors for one algorithm. Emits `value_changed(name, value)`."""

    value_changed = Signal(str, object)
    point_pick_toggled = Signal(str, bool)   # a point parameter's ⌖ Pick button

    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)
        self._editors: dict[str, _ParamEditor] = {}

    def build(self, alg: Algorithm | None, values: dict[str, Any], defaults: dict[str, Any] | None = None) -> None:
        """Editors for `alg`'s parameters showing `values`; `defaults` are what a reset returns to."""
        defaults = defaults or {}
        while self._layout.count():
            item = self._layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._editors.clear()
        if alg is None:
            return
        if not alg.params:
            self._layout.addWidget(QLabel("No parameters."))
            return
        dials: QHBoxLayout | None = None   # the row the last angle went in, while angles follow
        for name, spec in alg.params.items():
            default = defaults.get(name, spec.default)
            editor = _ParamEditor(spec, default)
            editor.set_value(values.get(name, default))
            editor.named_changed.connect(self.value_changed)
            editor.pick_toggled.connect(self.point_pick_toggled)
            if spec.spatial:
                editor.setToolTip(f"Pixels on an image {REFERENCE_LONG_SIDE} px on its long side; "
                                  "scaled to the actual image, so it looks the same at any size")
            if spec.type == "angle":
                if dials is None or dials.count() >= _DIALS_PER_ROW:
                    row = QWidget()
                    dials = QHBoxLayout(row)
                    dials.setContentsMargins(0, 0, 0, 0)
                    self._layout.addWidget(row)
                dials.addWidget(editor, 1, Qt.AlignmentFlag.AlignTop)
            else:
                dials = None
                self._layout.addWidget(editor)
            self._editors[name] = editor
        align_names(self.name_labels())  # one name column, so the controls line up

    def name_labels(self) -> list["NameLabel"]:
        """The parameters' name labels (angles have none), for aligning other rows with them."""
        return [e.label for e in self._editors.values() if e.label is not None]

    def set_value(self, name: str, value: Any) -> None:
        """Show a new value for one parameter (e.g. placed on the viewer) without emitting."""
        if name in self._editors:
            self._editors[name].set_value(value)

    def set_point_picking(self, name: str | None) -> None:
        """Show the Pick button of point `name` on and every other one off, without emitting."""
        for n, editor in self._editors.items():
            editor.set_picking(n == name)
