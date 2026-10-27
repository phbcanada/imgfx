"""Main window: stages (left), the selected stage's settings (center), result viewer (right)."""

import logging
from pathlib import Path

from PySide6.QtCore import QSettings, QSignalBlocker, Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QSpinBox, QSplitter, QVBoxLayout, QWidget,
)

from imgfx import fields
from imgfx.algorithms import Algorithm, discover
from imgfx.graph import Evaluator, FileStage, NeedsRun, Pipeline, PipelineError, StageCache, StageError
from imgfx.gui.console import LEVELS as CONSOLE_LEVELS, Console
from imgfx.gui.histogram import HistogramWidget
from imgfx.gui.preview import PreviewController, Rendered
from imgfx.gui.spinner import Spinner
from imgfx.gui.stage_list import StageList
from imgfx.gui.stage_panel import StagePanel
from imgfx.gui.viewer import Viewer
from imgfx.io import RAW_EXTENSIONS
from imgfx.proxy import DEFAULT_MAX_LONG_SIDE

log = logging.getLogger(__name__)

_RAW_PATTERNS = " ".join(f"*{ext} *{ext.upper()}" for ext in sorted(RAW_EXTENSIONS))
IMAGE_FILTER = (
    f"Images (*.png *.jpg *.jpeg *.tif *.tiff *.exr *.hdr *.bmp *.webp {_RAW_PATTERNS});;"
    f"Camera raw ({_RAW_PATTERNS});;"
    "All files (*)"
)


def _heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("font-weight: bold; font-size: 14px;")
    return label


class MainWindow(QMainWindow):
    def __init__(self, max_long_side: int = DEFAULT_MAX_LONG_SIDE):
        super().__init__()
        self.setWindowTitle("imgfx")
        self._last_dir = ""
        self.algorithms: dict[str, Algorithm] = {}
        self.pipeline = self._restore_pipeline()
        self._run_ids: set[int] = set()        # LIVE = False stages the user asked to run
        self._notes: dict[int, str] = {}       # per stage: "error", "needs Run"
        self._thumbs: dict = {}
        self._canvas_size = None

        self.evaluator = Evaluator(self.algorithms, StageCache(), max_long_side)
        self.preview = PreviewController(self.evaluator, self)
        self.preview.rendered.connect(self._on_rendered)
        self.preview.failed.connect(self._on_failed)
        self.spinner = Spinner()
        self.preview.busy.connect(self.spinner.set_busy)

        # Left: stages
        self.stage_list = StageList()
        self.stage_list.selected.connect(self._on_selected)
        self.stage_list.add_file_requested.connect(self.add_file_dialog)
        self.stage_list.add_algorithm_requested.connect(self.add_algorithm)
        self.stage_list.remove_requested.connect(self.remove_stage)
        self.stage_list.move_requested.connect(self.move_stage)
        self.stage_list.output_requested.connect(self.set_output)
        self.stage_list.file_dropped.connect(self.add_file)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(_heading("Stages"))
        left_layout.addWidget(self.stage_list, 1)

        # Center: the selected stage
        self.histogram = HistogramWidget()
        self.stage_panel = StagePanel()
        self.stage_panel.value_changed.connect(self._on_value_changed)
        self.stage_panel.input_changed.connect(self._on_input_changed)
        self.stage_panel.run_requested.connect(self._on_run)
        self.stage_panel.replace_file_requested.connect(self.replace_file_dialog)
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.addWidget(self.histogram)
        center_layout.addSpacing(6)
        center_layout.addWidget(self.stage_panel, 1)

        # Right: result
        self.viewer = Viewer()
        self.viewer.zoom_changed.connect(self._on_zoom)
        self.viewing_label = QLabel()
        self.canvas_label = QLabel("Canvas: —")
        # Without file stages the canvas size is set here (a file sets it otherwise).
        self.canvas_edit = QWidget()
        edit_layout = QHBoxLayout(self.canvas_edit)
        edit_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas_w, self.canvas_h = QSpinBox(), QSpinBox()
        for spin in (self.canvas_w, self.canvas_h):
            spin.setRange(16, 20000)
            spin.setKeyboardTracking(False)
            spin.setToolTip("Full-resolution canvas size, used while there are no file stages")
            spin.valueChanged.connect(self._on_canvas_size)
        edit_layout.addWidget(QLabel("Canvas:"))
        edit_layout.addWidget(self.canvas_w)
        edit_layout.addWidget(QLabel("×"))
        edit_layout.addWidget(self.canvas_h)
        header = QHBoxLayout()
        header.addWidget(_heading("Result"))
        header.addWidget(self.viewing_label)
        header.addWidget(self.spinner)
        header.addStretch(1)
        header.addWidget(self.canvas_label)
        header.addWidget(self.canvas_edit)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addLayout(header)
        right_layout.addWidget(self.viewer, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(center)
        splitter.addWidget(right)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 0)
        splitter.setStretchFactor(2, 1)
        splitter.setSizes([300, 360, 940])
        self._columns = splitter

        # Bottom: console spanning the full width
        self.console = Console()
        self.console.attach()
        outer = QSplitter(Qt.Orientation.Vertical)
        outer.addWidget(splitter)
        outer.addWidget(self.console)
        outer.setStretchFactor(0, 1)
        outer.setStretchFactor(1, 0)
        outer.setSizes([760, 160])
        self._outer = outer
        self.setCentralWidget(outer)

        self._info_label = QLabel()
        self._zoom_label = QLabel()
        self.statusBar().addWidget(self._info_label, 1)
        self.statusBar().addPermanentWidget(self._zoom_label)

        self._build_menus()
        self._restore_settings()
        self.reload_algorithms()

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(QAction("&Add File…", self, shortcut=QKeySequence.StandardKey.Open,
                                    triggered=self.add_file_dialog))
        file_menu.addAction(QAction("&New Pipeline", self, shortcut=QKeySequence.StandardKey.New,
                                    triggered=self.new_pipeline))
        file_menu.addAction(QAction("&Reload Algorithms", self, shortcut=QKeySequence("Ctrl+R"),
                                    triggered=self.reload_algorithms))
        file_menu.addSeparator()
        file_menu.addAction(QAction("&Quit", self, shortcut=QKeySequence.StandardKey.Quit, triggered=self.close))

        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(QAction("&Fit to Window", self, shortcut=QKeySequence("F"), triggered=self.viewer.fit))
        view_menu.addAction(QAction("&Actual Pixels", self, shortcut=QKeySequence("1"),
                                    triggered=self.viewer.actual_pixels))
        view_menu.addSeparator()
        self._console_act = QAction(
            "Show &Console", self, shortcut=QKeySequence("Ctrl+J"), checkable=True, checked=True
        )
        self._console_act.toggled.connect(self.console.setVisible)
        clear_act = QAction("C&lear Console", self, shortcut=QKeySequence("Ctrl+K"), triggered=self.console.clear)
        view_menu.addAction(self._console_act)
        view_menu.addAction(clear_act)

        level_menu = view_menu.addMenu("Console &Level")
        self._level_group = QActionGroup(self)
        for name, level in CONSOLE_LEVELS:
            act = QAction(name, self, checkable=True, checked=level == self.console.min_level())
            act.setData(level)
            act.triggered.connect(lambda _=False, lv=level: self.console.set_min_level(lv))
            self._level_group.addAction(act)
            level_menu.addAction(act)

        stage_menu = self.menuBar().addMenu("&Stage")
        stage_menu.addAction(QAction("Make &Output Stage", self, shortcut=QKeySequence("O"),
                                     toolTip="Mark the selected stage as the output (★)", triggered=self.set_output))

    # --- settings ---

    def _restore_settings(self) -> None:
        s = QSettings()
        geometry = s.value("window/geometry")
        if geometry is None or not self.restoreGeometry(geometry):
            self.resize(1600, 950)
        for key, splitter in (("window/columns", self._columns), ("window/outer", self._outer)):
            state = s.value(key)
            if state is not None:
                splitter.restoreState(state)
        self._console_act.setChecked(s.value("console/visible", True, type=bool))
        level = s.value("console/level", self.console.min_level(), type=int)
        for act in self._level_group.actions():
            if act.data() == level:
                act.trigger()

    def _save_settings(self) -> None:
        s = QSettings()
        s.setValue("window/geometry", self.saveGeometry())
        s.setValue("window/columns", self._columns.saveState())
        s.setValue("window/outer", self._outer.saveState())
        s.setValue("console/visible", self._console_act.isChecked())
        s.setValue("console/level", self.console.min_level())
        s.remove("view/output")  # the old "Always Show Output Stage" toggle

    @staticmethod
    def _restore_pipeline() -> Pipeline:
        text = QSettings().value("pipeline/json")
        if not text:
            return Pipeline()
        try:
            p = Pipeline.loads(text)
        except Exception as e:  # a stale or damaged save must not stop the app starting
            log.warning("Could not restore the last pipeline: %s", e)
            return Pipeline()
        log.info("Restored the last pipeline (%d stage(s))", len(p.stages))
        return p

    def _save_pipeline(self) -> None:
        QSettings().setValue("pipeline/json", self.pipeline.dumps())

    def closeEvent(self, event):
        self._save_settings()
        self._save_pipeline()
        self.console.detach()
        super().closeEvent(event)

    # --- algorithms ---

    def reload_algorithms(self) -> None:
        results = discover()
        self.algorithms = {r.id: r for r in results if isinstance(r, Algorithm)}
        failed = len(results) - len(self.algorithms)
        log.info("Loaded %d algorithm(s)%s", len(self.algorithms), f", {failed} failed" if failed else "")
        self.evaluator.algorithms = self.algorithms
        for note in self.pipeline.update_algorithms(self.algorithms):
            log.debug(note)
        self.stage_list.set_algorithms(results)
        self._changed(structure=True)

    # --- editing the pipeline ---

    def _selected(self) -> int | None:
        return self.stage_list.current_id()

    def add_file_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add image file", self._last_dir, IMAGE_FILTER)
        for path in paths:
            self.add_file(path)

    def add_file(self, path: str) -> None:
        self._last_dir = str(Path(path).parent)
        after = self._selected()
        if not any(isinstance(s, FileStage) for s in self.pipeline.stages):
            after = None
        sid = self.pipeline.add_file(path, after=after)
        if not any(isinstance(s, FileStage) for s in self.pipeline.stages if s.id != sid) and self.pipeline.index(sid):
            self.pipeline.move(sid, 0)  # the first file sets the canvas
        log.info("Added %s", path)
        self._changed(structure=True, select=sid)

    def open_image(self, path: str) -> None:
        """Command line: replace the canvas file, or add one if there is none."""
        first = self.pipeline.snapshot().canvas_file()
        if first is None:
            self.add_file(path)
        else:
            self.pipeline.set_path(first.id, path)
            self._changed(structure=True, select=first.id)

    def replace_file_dialog(self) -> None:
        sid = self._selected()
        if sid is None or not isinstance(self.pipeline.stage(sid), FileStage):
            return
        path, _ = QFileDialog.getOpenFileName(self, "Replace image file", self._last_dir, IMAGE_FILTER)
        if path:
            self._last_dir = str(Path(path).parent)
            self.pipeline.set_path(sid, path)
            self._changed(structure=True)

    def add_algorithm(self, alg_id: str) -> None:
        alg = self.algorithms[alg_id]
        sid = self.pipeline.add_algorithm(alg, self.algorithms, after=self._selected())
        self.pipeline.set_values(sid, alg.defaults(self._first_input_referred(sid)))
        self._changed(structure=True, select=sid)

    def _first_input_referred(self, stage_id: int) -> str | None:
        """"display" or "scene" for the stage's first input, if it has been evaluated."""
        stage = self.pipeline.stage(stage_id)
        if isinstance(stage, FileStage) or not stage.inputs or stage.inputs[0] is None:
            return None
        cached = self.evaluator.cached(self.pipeline.snapshot(), stage.inputs[0])
        return cached.referred if cached else None

    def remove_stage(self) -> None:
        sid = self._selected()
        if sid is None:
            return
        try:
            i = self.pipeline.index(sid)
            self.pipeline.remove(sid, self.algorithms)
        except PipelineError as e:
            self.statusBar().showMessage(str(e), 5000)
            return
        rest = self.pipeline.stages
        self._changed(structure=True, select=rest[min(i, len(rest) - 1)].id if rest else None)

    def move_stage(self, delta: int) -> None:
        sid = self._selected()
        if sid is None:
            return
        i = self.pipeline.index(sid) + delta
        if self.pipeline.can_move(sid, i):
            self.pipeline.move(sid, i)
            self._changed(structure=True, select=sid)

    def set_output(self) -> None:
        sid = self._selected()
        if sid is not None:
            self.pipeline.set_output(sid)
            self._changed(structure=True, select=sid)

    def new_pipeline(self) -> None:
        if self.pipeline.stages and QMessageBox.question(
            self, "New Pipeline", "Remove every stage and start again?"
        ) != QMessageBox.StandardButton.Yes:
            return
        self.pipeline = Pipeline()
        self._changed(structure=True)

    def _on_value_changed(self, name: str, value) -> None:
        sid = self._selected()
        if sid is not None:
            self.pipeline.set_value(sid, name, value)
            self._changed()

    def _on_input_changed(self, index: int, source) -> None:
        sid = self._selected()
        if sid is not None:
            self.pipeline.set_input(sid, index, source)
            self._changed(structure=True)

    def _on_canvas_size(self) -> None:
        size = (self.canvas_w.value(), self.canvas_h.value())
        if size != self.pipeline.canvas_size:
            self.pipeline.set_canvas_size(*size)
            self._changed()

    def _show_canvas_size(self) -> None:
        """The editable size without file stages, the canvas file's size (as text) otherwise."""
        editable = self.pipeline.snapshot().canvas_file() is None
        self.canvas_edit.setVisible(editable)
        self.canvas_label.setVisible(not editable)
        if editable:
            for spin, v in zip((self.canvas_w, self.canvas_h), self.pipeline.canvas_size):
                with QSignalBlocker(spin):
                    spin.setValue(v)

    def _on_run(self) -> None:
        sid = self._selected()
        if sid is not None:
            self._run_ids.add(sid)
            self.stage_panel.set_running(True)
            self.stage_panel.clear_error()  # "click Run" no longer applies
            self._request(side_run=None if self._feeds_output(sid) else sid)

    def _on_selected(self, sid) -> None:
        self._show_panel()
        self._request()

    def _changed(self, structure: bool = False, select: int | None = None) -> None:
        """After any edit: save, redraw the list (if stages or wiring changed), re-render."""
        self._save_pipeline()
        if structure:
            if select is None and self._selected() not in {s.id for s in self.pipeline.stages}:
                select = self.pipeline.output_id()
            self.stage_list.refresh(self.pipeline, self.algorithms, self._thumbs, self._notes, select)
            self._update_types()
            self._show_panel()
        self._request()

    def _show_panel(self) -> None:
        sid = self._selected()
        info, defaults = "", None
        if sid is not None:
            stage = self.pipeline.stage(sid)
            if isinstance(stage, FileStage):
                cached = self.evaluator.cached(self.pipeline.snapshot(), sid)
                if cached is not None and cached.full_size:
                    w, h = cached.full_size
                    info = f"{w} × {h}, {cached.referred}-referred"
            elif stage.algorithm in self.algorithms:
                defaults = self.algorithms[stage.algorithm].defaults(self._first_input_referred(sid))
        self.stage_panel.show_stage(self.pipeline, sid, self.algorithms, info, defaults)

    # --- rendering ---

    def _viewed(self) -> int | None:
        """The viewer always shows the output stage (★); selecting a stage only edits it."""
        return self.pipeline.output_id()

    def _feeds_output(self, stage_id: int) -> bool:
        """Whether evaluating the output evaluates `stage_id` (it is the output or upstream of it)."""
        todo, seen = [self.pipeline.output_id()], set()
        while todo:
            sid = todo.pop()
            if sid is None or sid in seen:
                continue
            seen.add(sid)
            stage = self.pipeline.stage(sid)
            todo.extend(getattr(stage, "inputs", ()))
        return stage_id in seen

    def _request(self, side_run: int | None = None) -> None:
        """Evaluate the output stage, or `side_run`: a stage the user asked to Run that the
        output doesn't use (its thumbnail updates; the viewer keeps showing the output)."""
        self._show_canvas_size()
        if side_run is not None:
            self.preview.request(self.pipeline.snapshot(), side_run, frozenset(self._run_ids))
            return
        viewed = self._viewed()
        if viewed is None:
            self.viewer.clear()
            self.histogram.set_histogram(None)
            self.viewing_label.setText("")
            self.canvas_label.setText("Canvas: —")
            return
        n = self.pipeline.index(viewed) + 1
        self.viewing_label.setText(f"· stage {n}" + (" (output)" if viewed == self.pipeline.output_id() else ""))
        self.preview.request(self.pipeline.snapshot(), viewed, frozenset(self._run_ids))

    def _on_rendered(self, rendered: Rendered, thumbs: dict) -> None:
        self._run_ids.clear()
        self.stage_panel.set_running(False)
        self._notes = {k: v for k, v in self._notes.items() if k not in thumbs}
        self._update_thumbs(thumbs)
        self.stage_panel.clear_error()
        if rendered.stage_id != self.pipeline.output_id():
            return  # a side run (see _request): the viewer keeps showing the output
        self.histogram.setVisible(rendered.histogram is not None)
        self.histogram.set_histogram(rendered.histogram)
        c = rendered.canvas
        size = (c.full_width, c.full_height)
        self.viewer.set_image(rendered.image, keep_view=size == self._canvas_size)
        self._canvas_size = size
        self.canvas_label.setText(f"Canvas: {c.full_width} × {c.full_height}")
        self._info_label.setText(f"proxy {c.width} × {c.height}  ·  scale {c.scale:.3f}")
        sid = self._selected()
        if sid is not None and isinstance(self.pipeline.stage(sid), FileStage):
            self._show_panel()  # file info is known now

    def _on_failed(self, error, thumbs: dict) -> None:
        self._run_ids.clear()
        self.stage_panel.set_running(False)
        self.viewer.clear()  # don't leave another stage's result under this stage's name
        self.histogram.set_histogram(None)
        sid = error.stage_id
        known = any(s.id == sid for s in self.pipeline.stages)
        n = self.pipeline.index(sid) + 1 if known else None
        if isinstance(error, NeedsRun):
            self._notes[sid] = "needs Run"
            self.stage_panel.show_error(f"Stage {n} is slow and runs only on request: select it and click Run.")
        else:
            if known:
                self._notes[sid] = "error"
            self.stage_panel.show_error(f"Stage {n}: {error}" if known else str(error))
        self._update_thumbs(thumbs)

    def _update_thumbs(self, thumbs: dict) -> None:
        self._thumbs = thumbs
        self.stage_list.set_thumbnails(thumbs, self._notes)
        self._update_types()

    def _update_types(self) -> None:
        """Show each evaluated stage's actual output type (e.g. rgb or rgba for a file)."""
        snap = self.pipeline.snapshot()
        types = {}
        for s in snap.stages:
            cached = self.evaluator.cached(snap, s.id)
            if cached is not None:
                types[s.id] = fields.data_type(cached.array)
        self.stage_list.set_types(types)

    def _on_zoom(self, zoom: float) -> None:
        self._zoom_label.setText(f"Zoom {zoom * 100:.0f}%")
