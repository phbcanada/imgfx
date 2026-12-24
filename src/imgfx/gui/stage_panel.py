"""Center column: the selected stage's inputs, parameters, Run button and errors."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QComboBox, QFormLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from imgfx import fields
from imgfx.algorithms import Algorithm
from imgfx.graph import AlgoStage, FileStage, Pipeline
from imgfx.gui import wheel
from imgfx.gui.param_panel import CONTROL_WIDTH, NameLabel, ParamPanel, align_names


class StagePanel(QWidget):
    value_changed = Signal(str, object)        # parameter name, value
    input_changed = Signal(int, object)        # input index, source stage id or None
    run_requested = Signal()
    replace_file_requested = Signal()
    pick_toggled = Signal(bool)                # the eyedropper turned on or off
    point_pick_toggled = Signal(str, bool)     # a point parameter's ⌖ Pick button

    def __init__(self, parent=None):
        super().__init__(parent)
        self._title = QLabel()
        self._title.setStyleSheet("font-weight: bold;")
        self._description = QLabel()
        self._description.setWordWrap(True)
        self._description.setStyleSheet("color: #666;")

        self._inputs_box = QWidget()
        self._inputs = QFormLayout(self._inputs_box)
        self._inputs.setContentsMargins(0, 0, 0, 0)
        # Laid out as the parameter rows: names right-aligned in the same column.
        self._inputs.setHorizontalSpacing(6)
        self._inputs.setVerticalSpacing(6)
        self._inputs.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._inputs.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)  # macOS centres it
        self._inputs.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)

        self._params = ParamPanel()
        self._params.value_changed.connect(self.value_changed)
        self._params.point_pick_toggled.connect(self.point_pick_toggled)

        self._run = QPushButton("Run")
        self._run.setToolTip("This algorithm is slow, so it runs only when asked")
        self._run.clicked.connect(self.run_requested)
        self._replace = QPushButton("Replace File…")
        self._replace.clicked.connect(self.replace_file_requested)
        self._pick = QPushButton("Pick Colour")
        self._pick.setCheckable(True)
        self._pick.setToolTip("Click the viewer to select colours like the one clicked; Shift-click adds to the "
                              "selection. The viewer shows this stage's first input meanwhile. (I; Esc ends)")
        self._pick.toggled.connect(self.pick_toggled)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._title)
        layout.addWidget(self._description)
        layout.addSpacing(6)
        layout.addWidget(self._inputs_box)
        layout.addSpacing(6)
        layout.addWidget(self._pick)
        layout.addWidget(self._params)
        layout.addWidget(self._run)
        layout.addWidget(self._replace)
        layout.addStretch(1)
        self.show_stage(None, None, {})

    def show_stage(
        self,
        pipeline: Pipeline | None,
        stage_id: int | None,
        algorithms: dict[str, Algorithm],
        file_info: str = "",
        defaults: dict[str, Any] | None = None,
        slow_on_request: bool = True,
    ) -> None:
        """Show one stage. `defaults` are what double-clicking a slider resets to;
        `slow_on_request`: slow stages wait for Run, so they get a Run button."""
        self._clear_inputs()
        self._run.hide()
        self._replace.hide()
        self._pick.hide()
        if pipeline is None or stage_id is None:
            self._title.setText("No stage selected")
            self._description.setText("Add an image file with + File…, then algorithms from the menus above the network.")
            self._params.build(None, {})
            return
        stage = pipeline.stage(stage_id)
        n = pipeline.index(stage_id) + 1
        if isinstance(stage, FileStage):
            self._title.setText(f"{n} · {stage.title}")
            if stage.path is None:
                hint = f" ({stage.hint})" if stage.hint else ""
                self._description.setText(f"Choose a file for {stage.slot or 'this slot'}{hint} with Replace File….")
            else:
                self._description.setText(f"{stage.path}\n{file_info}".strip())
            self._params.build(None, {})
            self._replace.show()
            return
        alg = algorithms.get(stage.algorithm)
        if alg is None:
            self._title.setText(f"{n} · {stage.name or stage.algorithm}")
            self._description.setText(f"Algorithm {stage.algorithm!r} is not loaded: it is missing or broken (see the console).")
            self._params.build(None, {})
            return
        self._title.setText(f"{n} · {alg.name}")
        self._description.setText(alg.description)
        self._fill_inputs(pipeline, stage, alg, algorithms)
        self._params.build(alg, stage.values, defaults)
        align_names(self._input_labels() + self._params.name_labels())
        self._run.setVisible(slow_on_request and not alg.live)
        if alg.pick is not None:
            self._pick.show()
            connected = bool(stage.inputs) and stage.inputs[0] is not None
            self._pick.setEnabled(connected)
            if not connected:
                self.set_picking(False)

    def set_also_selected(self, n: int) -> None:
        """Note under the title that `n` more stages are selected in the network."""
        title = self._title.text().split("\n")[0]
        self._title.setText(f"{title}\n+ {n} more selected" if n > 0 else title)

    def set_picking(self, on: bool) -> None:
        """Show the eyedropper as on or off without emitting `pick_toggled`."""
        with QSignalBlocker(self._pick):
            self._pick.setChecked(on)

    def set_param_value(self, name: str, value) -> None:
        """Show a parameter's new value (placed on the viewer) without emitting."""
        self._params.set_value(name, value)

    def set_point_picking(self, name: str | None) -> None:
        """Show point `name`'s Pick button on (None: all off) without emitting."""
        self._params.set_point_picking(name)

    def can_pick(self) -> bool:
        return not self._pick.isHidden() and self._pick.isEnabled()

    def _clear_inputs(self) -> None:
        """Remove the input rows. The widgets are deleted later, not now: this runs from a
        drop-down's own signal when an input is changed, and deleting that drop-down while
        Qt is still handling its click crashes (use after free)."""
        while self._inputs.rowCount():
            row = self._inputs.takeRow(0)
            for item in (row.labelItem, row.fieldItem):
                if item is not None and item.widget() is not None:
                    item.widget().hide()
                    item.widget().deleteLater()

    def _fill_inputs(self, pipeline: Pipeline, stage: AlgoStage, alg: Algorithm, algorithms) -> None:
        # Any stage that doesn't depend on this one (the list is re-sorted if needed).
        sources = [(n, s) for n, s in enumerate(pipeline.stages, start=1) if pipeline.can_connect(stage.id, s.id)]
        for i, (name, declared, src) in enumerate(zip(alg.inputs, alg.types, stage.inputs)):
            combo = QComboBox()
            combo.setMinimumWidth(CONTROL_WIDTH)
            wheel.guard(combo)
            combo.addItem("—", None)
            for n, s in sources:
                how = pipeline.connection(declared, s.id, algorithms)
                if how is not None:
                    combo.addItem(f"{n} · {_stage_name(s, algorithms)}{_CONVERSION_NOTE[how]}", s.id)
            index = combo.findData(src)
            combo.setCurrentIndex(index if index >= 0 else 0)
            combo.currentIndexChanged.connect(lambda _=0, c=combo, k=i: self.input_changed.emit(k, c.currentData()))
            accepted = declared.replace("|", " or ")
            label = NameLabel(f"{name.capitalize()} ({accepted})")
            label.setToolTip(f"Accepts {accepted}"
                             + (", or an rgba image's alpha" if fields.accepts(declared, "scalar")
                                and not fields.accepts(declared, "rgba") else "")
                             + (", or a scalar as grey" if fields.accepts(declared, "rgb")
                                and not fields.accepts(declared, "scalar") else ""))
            self._inputs.addRow(label, combo)

    def _input_labels(self) -> list[NameLabel]:
        labels = (self._inputs.itemAt(r, QFormLayout.ItemRole.LabelRole) for r in range(self._inputs.rowCount()))
        return [item.widget() for item in labels if item is not None and isinstance(item.widget(), NameLabel)]

    def set_running(self, running: bool) -> None:
        """While a requested run is in progress the Run button is disabled and says so."""
        self._run.setEnabled(not running)
        self._run.setText("Running…" if running else "Run")


# Shown after a stage in an input's drop-down when it reaches the input through a conversion.
_CONVERSION_NOTE = {"": "", fields.ALPHA: " (alpha)", fields.GREY: " (as grey)"}


def _stage_name(stage, algorithms) -> str:
    if isinstance(stage, FileStage):
        return stage.title
    alg = algorithms.get(stage.algorithm)
    return alg.name if alg else stage.name or stage.algorithm
