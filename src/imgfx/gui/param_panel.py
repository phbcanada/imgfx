"""Parameter panel built automatically from an algorithm's PARAMS.

Numeric parameters with a min and max get a label/value line above a
full-width slider; double-clicking the slider resets it to its default.
Numeric parameters without bounds fall back to a spin box. A seed is a spin box
with a 🎲 button that picks a new random seed. A color is a swatch that opens a
color dialog, its hex code, and a ↺ button that resets it to the default.
"""

import math
import random
from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from imgfx.algorithms import SEED_MAX, Algorithm, ParamSpec

# Slider resolution for floats without a step.
_FLOAT_SLIDER_STEPS = 1000


def _hex(rgb) -> str:
    return "#" + "".join(f"{round(c * 255):02x}" for c in rgb)


class _ResetSlider(QSlider):
    double_clicked = Signal()

    def mouseDoubleClickEvent(self, event):
        self.double_clicked.emit()
        event.accept()


class _ParamEditor(QWidget):
    """One parameter's controls. Emits `changed(value)` with the coerced value."""

    changed = Signal(object)

    def __init__(self, spec: ParamSpec, default: Any = None, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.default = spec.default if default is None else default  # may depend on the input
        self._slider: _ResetSlider | None = None
        self._value_label: QLabel | None = None
        self._spin: QSpinBox | QDoubleSpinBox | None = None
        self._check: QCheckBox | None = None
        self._combo: QComboBox | None = None
        self._swatch: QToolButton | None = None
        self._color: tuple[float, float, float] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        if spec.type == "bool":
            self._check = QCheckBox(spec.display_label)
            self._check.toggled.connect(lambda v: self.changed.emit(bool(v)))
            layout.addWidget(self._check)
            return

        top = QHBoxLayout()
        top.addWidget(QLabel(spec.display_label))
        top.addStretch(1)
        layout.addLayout(top)

        if spec.type == "seed":
            self._spin = QSpinBox()
            self._spin.setRange(0, SEED_MAX)
            self._spin.setKeyboardTracking(False)
            self._spin.valueChanged.connect(lambda v: self.changed.emit(int(v)))
            dice = QToolButton()
            dice.setText("🎲")
            dice.setToolTip("Pick a new random seed")
            dice.clicked.connect(lambda: self._spin.setValue(random.randint(0, SEED_MAX)))
            row = QHBoxLayout()
            row.addWidget(self._spin, 1)
            row.addWidget(dice)
            layout.addLayout(row)
        elif spec.type == "color":
            self._value_label = QLabel()
            top.addWidget(self._value_label)
            self._swatch = QToolButton()
            self._swatch.setToolTip("Pick a color")
            self._swatch.setMinimumHeight(22)
            self._swatch.clicked.connect(self._open_dialog)
            reset = QToolButton()
            reset.setText("↺")
            reset.setToolTip(f"Reset to {_hex(self.default)}")
            reset.clicked.connect(self.reset)
            row = QHBoxLayout()
            row.addWidget(self._swatch, 1)
            row.addWidget(reset)
            layout.addLayout(row)
        elif spec.type == "enum":
            self._combo = QComboBox()
            self._combo.addItems(spec.options)
            self._combo.currentTextChanged.connect(lambda v: self.changed.emit(v))
            layout.addWidget(self._combo)
        elif spec.min is not None and spec.max is not None:
            self._value_label = QLabel()
            top.addWidget(self._value_label)
            self._slider = _ResetSlider(Qt.Orientation.Horizontal)
            self._slider.setRange(0, self._slider_steps())
            self._slider.setToolTip(f"Double-click to reset to {self._format(self.default)}")
            self._slider.valueChanged.connect(self._from_slider)
            self._slider.double_clicked.connect(self.reset)
            layout.addWidget(self._slider)
        else:
            self._spin = self._make_spin()
            layout.addWidget(self._spin)

    # --- numeric helpers ---

    def _unit(self) -> float:
        """Value change per slider position."""
        if self.spec.type == "int":
            return float(self.spec.step or 1)
        if self.spec.step:
            return self.spec.step
        return (self.spec.max - self.spec.min) / _FLOAT_SLIDER_STEPS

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

    def _make_spin(self) -> QSpinBox | QDoubleSpinBox:
        if self.spec.type == "float":
            spin = QDoubleSpinBox()
            spin.setDecimals(4)
            spin.setSingleStep(self.spec.step or 0.1)
        else:
            spin = QSpinBox()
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
        if self._swatch is not None:
            self._color = value
            self._value_label.setText(_hex(value))
            self._swatch.setStyleSheet(f"QToolButton {{ background-color: {_hex(value)}; }}")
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

    def _from_slider(self, pos: int) -> None:
        value = self.spec.coerce(self.spec.min + pos * self._unit())
        self._value_label.setText(self._format(value))
        self.changed.emit(value)


class ParamPanel(QWidget):
    """Stack of editors for one algorithm. Emits `value_changed(name, value)`."""

    value_changed = Signal(str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(12)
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
        for name, spec in alg.params.items():
            default = defaults.get(name, spec.default)
            editor = _ParamEditor(spec, default)
            editor.set_value(values.get(name, default))
            editor.changed.connect(lambda v, n=name: self.value_changed.emit(n, v))
            if spec.spatial:
                editor.setToolTip("Measured in full-resolution pixels")
            self._layout.addWidget(editor)
            self._editors[name] = editor
