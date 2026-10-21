"""Parameter panel built automatically from an algorithm's PARAMS."""

import math
from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QSpinBox,
    QToolButton,
    QWidget,
)

from imgfx.algorithms import Algorithm, ParamSpec

_SLIDER_STEPS = 1000


class _ParamEditor(QWidget):
    """One parameter's controls. Emits `changed(value)` with the coerced value."""

    changed = Signal(object)

    def __init__(self, spec: ParamSpec, parent=None):
        super().__init__(parent)
        self.spec = spec
        self._slider: QSlider | None = None
        self._spin: QSpinBox | QDoubleSpinBox | None = None
        self._check: QCheckBox | None = None
        self._combo: QComboBox | None = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        suffix = " px" if spec.spatial else ""
        bounded = spec.min is not None and spec.max is not None

        if spec.type in ("float", "int"):
            if spec.type == "float":
                step = spec.step or ((spec.max - spec.min) / 100 if bounded else 0.1)
                spin = QDoubleSpinBox()
                spin.setDecimals(min(4, max(0, -math.floor(math.log10(step)))))
                spin.setSingleStep(step)
            else:
                spin = QSpinBox()
                spin.setSingleStep(int(spec.step or 1))
            spin.setRange(spec.min if spec.min is not None else -1e9, spec.max if spec.max is not None else 1e9)
            spin.setSuffix(suffix)
            spin.setKeyboardTracking(False)  # typing a number emits once, on Enter or focus out
            spin.valueChanged.connect(self._from_spin)
            self._spin = spin
            if bounded:
                slider = QSlider(Qt.Orientation.Horizontal)
                slider.setRange(0, _SLIDER_STEPS)
                slider.valueChanged.connect(self._from_slider)
                self._slider = slider
                layout.addWidget(slider, 1)
                spin.setFixedWidth(90)
            layout.addWidget(spin, 0 if bounded else 1)
        elif spec.type == "bool":
            self._check = QCheckBox()
            self._check.toggled.connect(lambda v: self.changed.emit(bool(v)))
            layout.addWidget(self._check, 1)
        elif spec.type == "enum":
            self._combo = QComboBox()
            self._combo.addItems(spec.options)
            self._combo.currentTextChanged.connect(lambda v: self.changed.emit(v))
            layout.addWidget(self._combo, 1)

        reset = QToolButton()
        reset.setText("↺")
        reset.setToolTip(f"Reset to default ({spec.default})")
        reset.setAutoRaise(True)
        reset.clicked.connect(self.reset)
        layout.addWidget(reset)

    # --- value plumbing ---

    def set_value(self, value: Any) -> None:
        """Show a value without emitting `changed`."""
        value = self.spec.coerce(value)
        if self._spin is not None:
            with QSignalBlocker(self._spin):
                self._spin.setValue(value)
            self._sync_slider(value)
        elif self._check is not None:
            with QSignalBlocker(self._check):
                self._check.setChecked(value)
        elif self._combo is not None:
            with QSignalBlocker(self._combo):
                self._combo.setCurrentText(value)

    def reset(self) -> None:
        self.set_value(self.spec.default)
        self.changed.emit(self.spec.default)

    def _sync_slider(self, value: float) -> None:
        if self._slider is None:
            return
        frac = (value - self.spec.min) / (self.spec.max - self.spec.min)
        with QSignalBlocker(self._slider):
            self._slider.setValue(round(frac * _SLIDER_STEPS))

    def _from_spin(self, value: float) -> None:
        self._sync_slider(value)
        self.changed.emit(self.spec.coerce(value))

    def _from_slider(self, pos: int) -> None:
        value = self.spec.min + (self.spec.max - self.spec.min) * pos / _SLIDER_STEPS
        if self.spec.type == "float" and self.spec.step:
            value = round(value / self.spec.step) * self.spec.step
        value = self.spec.coerce(value)
        with QSignalBlocker(self._spin):
            self._spin.setValue(value)
        self.changed.emit(value)


class ParamPanel(QWidget):
    """Form of editors for one algorithm. Emits `value_changed(name, value)`."""

    value_changed = Signal(str, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._form = QFormLayout(self)
        self._form.setContentsMargins(0, 0, 0, 0)
        self._form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._editors: dict[str, _ParamEditor] = {}

    def build(self, alg: Algorithm | None, values: dict[str, Any]) -> None:
        while self._form.rowCount():
            self._form.removeRow(0)
        self._editors.clear()
        if alg is None:
            return
        if not alg.params:
            self._form.addRow(QLabel("No parameters."))
            return
        for name, spec in alg.params.items():
            editor = _ParamEditor(spec)
            editor.set_value(values.get(name, spec.default))
            editor.changed.connect(lambda v, n=name: self.value_changed.emit(n, v))
            label = QLabel(spec.display_label)
            if spec.spatial:
                label.setToolTip("Measured in full-resolution pixels")
            self._form.addRow(label, editor)
            self._editors[name] = editor

    def set_values(self, values: dict[str, Any]) -> None:
        for name, editor in self._editors.items():
            if name in values:
                editor.set_value(values[name])
