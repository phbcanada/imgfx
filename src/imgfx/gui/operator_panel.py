"""Center column: operator picker, description, parameters and errors."""

from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from imgfx.algorithms import Algorithm, LoadError
from imgfx.gui.param_panel import ParamPanel

_NONE_ID = ""  # the built-in "None" operator: pass source A through


class OperatorPanel(QWidget):
    """Emits `changed` whenever the operator or any parameter value changes."""

    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._algorithms: dict[str, Algorithm] = {}
        self._values: dict[str, dict[str, Any]] = {}  # per algorithm id, kept for the session

        self._combo = QComboBox()
        self._combo.currentIndexChanged.connect(self._on_operator_changed)

        self._description = QLabel()
        self._description.setWordWrap(True)
        self._description.setStyleSheet("color: #666;")

        self._params = ParamPanel()
        self._params.value_changed.connect(self._on_value_changed)

        self._reset_all = QPushButton("Reset All")
        self._reset_all.clicked.connect(self._on_reset_all)
        reset_row = QHBoxLayout()
        reset_row.addStretch(1)
        reset_row.addWidget(self._reset_all)

        self._error = QLabel()
        self._error.setWordWrap(True)
        self._error.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._error.setStyleSheet("color: #c0392b; background: #fbeaea; padding: 6px; border-radius: 4px;")
        self._error.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._combo)
        layout.addWidget(self._description)
        layout.addSpacing(8)
        layout.addWidget(self._params)
        layout.addLayout(reset_row)
        layout.addWidget(self._error)
        layout.addStretch(1)

        self.set_algorithms([])

    # --- algorithms ---

    def set_algorithms(self, results: list[Algorithm | LoadError]) -> None:
        """Fill the picker, keeping the current selection and values where possible."""
        current = self._combo.currentData() or _NONE_ID
        self._algorithms = {r.id: r for r in results if isinstance(r, Algorithm)}

        with QSignalBlocker(self._combo):
            self._combo.clear()
            self._combo.addItem("None (show source)", _NONE_ID)
            model: QStandardItemModel = self._combo.model()
            for r in results:
                if isinstance(r, Algorithm):
                    self._combo.addItem(r.name, r.id)
                    if r.kind != "unary":
                        self._disable_last(model, f"{r.name}  ({r.kind}: not available yet)", r.description)
                else:
                    self._combo.addItem("", r.id)
                    self._disable_last(model, f"⚠ {r.path.name}  (failed to load)", r.message)
            index = self._combo.findData(current)
            self._combo.setCurrentIndex(index if index >= 0 and model.item(index).isEnabled() else 0)

        # Keep values for parameters that still exist, re-coerced to the new spec.
        for algo_id, alg in self._algorithms.items():
            old = self._values.get(algo_id, {})
            kept = {}
            for name, spec in alg.params.items():
                try:
                    kept[name] = spec.coerce(old[name]) if name in old else spec.default
                except (ValueError, TypeError):
                    kept[name] = spec.default
            self._values[algo_id] = kept
        self._on_operator_changed()

    @staticmethod
    def _disable_last(model: QStandardItemModel, text: str, tooltip: str) -> None:
        item = model.item(model.rowCount() - 1)
        item.setText(text)
        item.setToolTip(tooltip)
        item.setEnabled(False)

    def current(self) -> tuple[Algorithm | None, dict[str, Any]]:
        alg = self._algorithms.get(self._combo.currentData() or _NONE_ID)
        return alg, dict(self._values.get(alg.id, {})) if alg else {}

    # --- errors ---

    def show_error(self, message: str) -> None:
        self._error.setText(message)
        self._error.show()

    def clear_error(self) -> None:
        self._error.hide()

    # --- slots ---

    def _on_operator_changed(self, *_):
        alg, values = self.current()
        self._description.setText(alg.description if alg else "Shows source A unchanged.")
        self._params.build(alg, values)
        self._reset_all.setVisible(bool(alg and alg.params))
        self.clear_error()
        self.changed.emit()

    def _on_value_changed(self, name: str, value: Any) -> None:
        alg, _ = self.current()
        if alg is not None:
            self._values[alg.id][name] = value
            self.changed.emit()

    def _on_reset_all(self) -> None:
        alg, _ = self.current()
        if alg is not None:
            self._values[alg.id] = alg.defaults()
            self._params.set_values(self._values[alg.id])
            self.changed.emit()
