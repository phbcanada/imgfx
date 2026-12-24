"""Main window: stages (left), the selected stage's settings (center), result viewer (right)."""

import logging
from pathlib import Path

from PySide6.QtCore import QSettings, QSignalBlocker, QStandardPaths, Qt, QUrl
from PySide6.QtGui import QAction, QActionGroup, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QScrollArea, QSpinBox, QSplitter, QVBoxLayout,
    QWidget,
)

import numpy as np

from imgfx import color, document, fields, layout, render
from imgfx.history import Change, History, describe
from imgfx.pipeline import AlgorithmError, apply_pick, sample_colour
from imgfx.algorithms import Algorithm, discover
from imgfx.document import Document
from imgfx.graph import Evaluator, FileStage, NeedsRun, Pipeline, PipelineError, StageCache, StageError
from imgfx.gui.console import LEVELS as CONSOLE_LEVELS, Console
from imgfx.gui.histogram import HistogramWidget
from imgfx.gui.preview import PreviewController, Rendered, display_image
from imgfx.gui.render_panel import RenderBar, RenderDialog, RenderRunner
from imgfx.gui.spinner import Spinner
from imgfx.gui.node_view import NodeView
from imgfx.gui.stage_panel import StagePanel
from imgfx.gui.template_dialog import TemplateDialog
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
PIPELINE_FILTER = (f"Networks and render sidecars (*{document.EXTENSION} *.json);;"
                   f"imgfx networks (*{document.EXTENSION});;All files (*)")
MAX_RECENT = 10


# Width of the settings column beside the result: Wrap Solid's parameters, the
# widest panel, need 387 px, plus the scroll bar and margins.
SETTINGS_WIDTH = 430


def _grabbable(splitter: QSplitter) -> None:
    """Splitter bars with a steady grab area: the macOS style makes them 1 px wide and
    widens the grab area over the neighbouring widgets, so the cursor flickers between
    theirs and the split cursor."""
    splitter.setHandleWidth(7)


def _heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("font-weight: bold; font-size: 14px;")
    return label



def _is_templates_folder(folder: Path) -> bool:
    """Whether `folder` is (inside) the built-in or the user's templates folder."""
    folder = folder.absolute()
    for templates in (document.builtin_templates_dir(), document.user_templates_dir()):
        templates = templates.absolute()
        if folder == templates or templates in folder.parents:
            return True
    return False

class MainWindow(QMainWindow):
    def __init__(self, max_long_side: int = DEFAULT_MAX_LONG_SIDE):
        super().__init__()
        self.algorithms: dict[str, Algorithm] = {}
        self.pipeline = Pipeline()  # a new, empty pipeline (the command line may open a file)
        # The open .imgfx file (None: untitled) and whether the pipeline changed since it was saved.
        self._doc_path: Path | None = None
        self._modified = False
        # Undo and Redo: the steps, and the state the last edit left (to compare the next one with).
        self._history = History()
        self._baseline = self.pipeline.state()
        self._run_ids: set[int] = set()        # LIVE = False stages the user asked to run
        self._notes: dict[int, str] = {}       # per stage: "error", "needs Run"
        self._thumbs: dict = {}
        self._canvas_size = None

        self.evaluator = Evaluator(self.algorithms, StageCache(), max_long_side)
        self.preview = PreviewController(self.evaluator, self)
        self.preview.rendered.connect(self._on_rendered)
        self.preview.failed.connect(self._on_failed)

        # Bottom: the network of stages, full width
        self.node_view = NodeView()
        self.node_view.selected.connect(self._on_selected)
        self.node_view.add_file_requested.connect(self.add_file_dialog)
        self.node_view.add_algorithm_requested.connect(self.add_algorithm)
        self.node_view.remove_requested.connect(self.remove_stage)
        self.node_view.output_requested.connect(self.set_output)
        self.node_view.file_dropped.connect(self.add_file)
        self.node_view.moved.connect(self._on_moved)
        self.node_view.arrange_requested.connect(self.arrange)
        self.node_view.connect_requested.connect(self.connect_inputs)
        self.node_view.add_algorithm_at.connect(self.add_algorithm)
        self.node_view.enable_requested.connect(self.toggle_enabled)
        self.node_view.toggle_requested.connect(self.toggle_stage)
        self.node_view.duplicate_requested.connect(self.duplicate_stages)
        self.node_view.canvas_requested.connect(self.set_canvas_file)
        self.node_view.import_requested.connect(self.import_network)
        self.node_view.run_requested.connect(self._run_stage)
        self.setAcceptDrops(True)  # images and .imgfx files dropped anywhere in the window

        # Top right: the selected stage
        self.histogram = HistogramWidget()
        self.stage_panel = StagePanel()
        self.stage_panel.value_changed.connect(self._on_value_changed)
        self.stage_panel.input_changed.connect(self._on_input_changed)
        self.stage_panel.run_requested.connect(self._on_run)
        self.stage_panel.replace_file_requested.connect(self.replace_file_dialog)
        self.stage_panel.pick_toggled.connect(self.set_picking)
        self.stage_panel.point_pick_toggled.connect(self._on_point_pick_toggled)
        # The stage and point parameter being placed on the viewer (⌖ Pick), if any.
        self._point_pick: tuple[int, str] | None = None
        # The stage whose colour picker is on (the viewer shows its first input), and the
        # picture of that input, kept while its cache key stays the same.
        self._picking: int | None = None
        self._pick_view: tuple[str, object, object] | None = None
        center = QWidget()
        center_layout = QVBoxLayout(center)
        center_layout.addWidget(self.histogram)
        center_layout.addSpacing(6)
        scroll = QScrollArea()
        scroll.setWidget(self.stage_panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        center_layout.addWidget(scroll, 1)
        self.render_bar = RenderBar()
        self.render_bar.render_requested.connect(self.render_dialog)
        self.render_bar.cancel_requested.connect(self.cancel_render)
        self.render_bar.setFixedWidth(240)  # wide enough for "Stage 3 · Edges (3/7)"
        self.node_view.set_render_bar(self.render_bar)
        self.renderer = RenderRunner(self)
        self.renderer.progress.connect(self._on_render_progress)
        self.renderer.finished.connect(self._on_render_finished)

        # Top left: result
        self.viewer = Viewer()
        self.viewer.zoom_changed.connect(self._on_zoom)
        self.viewer.picked.connect(self._on_picked)
        self.spinner = Spinner(self.viewer)  # over the centre of the result
        self.preview.busy.connect(self.spinner.set_busy)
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
        header.addStretch(1)
        header.addWidget(self.canvas_label)
        header.addWidget(self.canvas_edit)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addLayout(header)
        right_layout.addWidget(self.viewer, 1)

        # The settings are a column of fixed width (the widest parameter panel's, plus a
        # scroll bar); the result takes the rest.
        center.setFixedWidth(SETTINGS_WIDTH)
        top = QWidget()
        top_layout = QHBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(0)
        top_layout.addWidget(right, 1)
        top_layout.addWidget(center)

        # Result and settings on top, the network below, the console at the bottom.
        self.console = Console()
        self.console.attach()
        outer = QSplitter(Qt.Orientation.Vertical)
        outer.addWidget(top)
        outer.addWidget(self.node_view)
        outer.addWidget(self.console)
        outer.setChildrenCollapsible(False)
        outer.setStretchFactor(0, 0)
        outer.setStretchFactor(1, 1)
        outer.setStretchFactor(2, 0)
        outer.setSizes([430, 420, 110])
        self._outer = outer
        _grabbable(outer)
        self.setCentralWidget(outer)

        self._info_label = QLabel()
        self._zoom_label = QLabel()
        self.statusBar().addWidget(self._info_label, 1)
        self.statusBar().addPermanentWidget(self._zoom_label)

        self._build_menus()
        self._restore_settings()
        self._update_title()
        self.reload_algorithms()

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction(QAction("&New Network", self, shortcut=QKeySequence.StandardKey.New,
                                    triggered=self.new_pipeline))
        self._template_menu = file_menu.addMenu("New from &Template")
        self._template_menu.setToolTipsVisible(True)
        self._template_menu.aboutToShow.connect(
            lambda: self._fill_template_menu(self._template_menu, self.open_document))
        self._append_menu = file_menu.addMenu("A&ppend Template")
        self._append_menu.setToolTipsVisible(True)
        self._append_menu.aboutToShow.connect(
            lambda: self._fill_template_menu(self._append_menu, self.append_template))
        file_menu.addAction(QAction("&Open…", self, shortcut=QKeySequence.StandardKey.Open,
                                    triggered=self.open_dialog))
        self._recent_menu = file_menu.addMenu("Open &Recent")
        self._recent_menu.aboutToShow.connect(self._fill_recent_menu)
        file_menu.addAction(QAction("&Import Network…", self, shortcut=QKeySequence("Ctrl+Shift+I"),
                                    toolTip="Add the stages of another saved network next to this one",
                                    triggered=self.import_dialog))
        file_menu.addSeparator()
        file_menu.addAction(QAction("&Save", self, shortcut=QKeySequence.StandardKey.Save, triggered=self.save))
        file_menu.addAction(QAction("Save &As…", self, shortcut=QKeySequence("Ctrl+Shift+S"),
                                    triggered=self.save_as))
        file_menu.addAction(QAction("Save as &Template…", self, triggered=self.save_as_template))
        file_menu.addSeparator()
        file_menu.addAction(QAction("&Add File…", self, triggered=self.add_file_dialog))
        file_menu.addAction(QAction("&Reload Algorithms", self, shortcut=QKeySequence("Ctrl+R"),
                                    triggered=self.reload_algorithms))
        file_menu.addSeparator()
        file_menu.addAction(QAction("Re&nder…", self, shortcut=QKeySequence("Ctrl+Shift+R"),
                                    triggered=self.render_dialog))
        file_menu.addSeparator()
        file_menu.addAction(QAction("&Quit", self, shortcut=QKeySequence.StandardKey.Quit, triggered=self.close))

        edit_menu = self.menuBar().addMenu("&Edit")
        self._undo_act = QAction("&Undo", self, shortcut=QKeySequence.StandardKey.Undo, triggered=self.undo)
        self._redo_act = QAction("&Redo", self, shortcut=QKeySequence.StandardKey.Redo, triggered=self.redo)
        edit_menu.addAction(self._undo_act)
        edit_menu.addAction(self._redo_act)
        self._update_undo_actions()

        view_menu = self.menuBar().addMenu("&View")
        view_menu.addAction(QAction("&Fit to Window", self, shortcut=QKeySequence("F"), triggered=self.viewer.fit))
        view_menu.addAction(QAction("&Actual Pixels", self, shortcut=QKeySequence("1"),
                                    triggered=lambda: self.viewer.actual_pixels()))
        zoom_in = QAction("Zoom &In", self, triggered=lambda: self.viewer.zoom_step(1))
        zoom_in.setShortcuts([QKeySequence("+"), QKeySequence("=")])
        view_menu.addAction(zoom_in)
        view_menu.addAction(QAction("Zoom &Out", self, shortcut=QKeySequence("-"),
                                    triggered=lambda: self.viewer.zoom_step(-1)))
        view_menu.addSeparator()
        view_menu.addAction(QAction("&Network Home", self, shortcut=QKeySequence("Shift+F"),
                                    triggered=self.node_view.fit))
        view_menu.addAction(QAction("A&rrange Network", self, shortcut=QKeySequence("L"),
                                    toolTip="Lay out all stages automatically", triggered=self.arrange))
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
        self._enable_act = QAction("&Disable Stage", self, shortcut=QKeySequence("X"), triggered=self.toggle_enabled,
                                   toolTip="Disable the selected stage (it passes its first input through), or enable it")
        stage_menu.addAction(self._enable_act)
        stage_menu.addAction(QAction("D&uplicate Stage", self, shortcut=QKeySequence("Ctrl+D"),
                                     toolTip="Copy the selected stages, with their settings and inputs",
                                     triggered=self.duplicate_stages))
        self._pick_act = QAction("&Pick Colour", self, shortcut=QKeySequence("I"), checkable=True,
                                 toolTip="Pick colours on the viewer for the selected stage (Shift-click adds)")
        self._pick_act.toggled.connect(self.set_picking)
        stage_menu.addAction(self._pick_act)
        stage_menu.addSeparator()
        self._on_request_act = QAction("&Run Slow Stages Only on Request", self, checkable=True,
                                       toolTip="Slow stages (e.g. Subject Matte) wait for Run instead of updating "
                                               "after every change")
        self._on_request_act.toggled.connect(self._on_request_toggled)
        stage_menu.addAction(self._on_request_act)
        stop_pick = QAction("Stop Picking", self, shortcut=QKeySequence(Qt.Key.Key_Escape),
                            triggered=self._stop_picking)
        self.addAction(stop_pick)

    # --- settings ---

    def _restore_settings(self) -> None:
        s = QSettings()
        geometry = s.value("window/geometry")
        if geometry is None or not self.restoreGeometry(geometry):
            self.resize(1600, 950)
        state = s.value("window/main")
        if state is not None:
            self._outer.restoreState(state)
        self._console_act.setChecked(s.value("console/visible", True, type=bool))
        self._on_request_act.setChecked(s.value("stages/slow_on_request", False, type=bool))
        level = s.value("console/level", self.console.min_level(), type=int)
        for act in self._level_group.actions():
            if act.data() == level:
                act.trigger()

    def _save_settings(self) -> None:
        s = QSettings()
        s.setValue("window/geometry", self.saveGeometry())
        s.setValue("window/main", self._outer.saveState())
        s.remove("window/top")  # the splitter beside the settings, before they had a fixed width
        s.remove("window/columns")  # the three-column layout before the network view
        s.remove("window/outer")
        s.setValue("console/visible", self._console_act.isChecked())
        s.setValue("console/level", self.console.min_level())
        s.setValue("stages/slow_on_request", self._on_request_act.isChecked())
        s.remove("view/output")  # the old "Always Show Output Stage" toggle
        s.remove("pipeline")     # the old autosave: the pipeline is no longer kept between sessions

    def closeEvent(self, event):
        if self.renderer.running() and QMessageBox.question(
            self, "imgfx", "A render is running. Cancel it and quit?"
        ) != QMessageBox.StandardButton.Yes:
            event.ignore()
            return
        if not self._maybe_save():
            event.ignore()
            return
        self.renderer.wait()
        self._save_settings()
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
        self.node_view.set_algorithms(results)
        self._changed(structure=True, edit=False)

    # --- pipeline files ---

    def _update_title(self) -> None:
        name = self._doc_path.name if self._doc_path else "Untitled"
        self.setWindowTitle(f"{name}[*] — imgfx")
        self.setWindowFilePath(str(self._doc_path) if self._doc_path else "")
        self.setWindowModified(self._modified)

    def _unsaved(self) -> bool:
        """Changes that would be lost: an edited file, or an untitled pipeline with stages."""
        return self._modified and (self._doc_path is not None or bool(self.pipeline.stages))

    def _maybe_save(self) -> bool:
        """Before the pipeline is replaced or the app quits: Save, Don't Save or Cancel (False)."""
        if not self._unsaved():
            return True
        answer = self._ask_save(self._doc_path.name if self._doc_path else "this network")
        if answer == QMessageBox.StandardButton.Save:
            return self.save()
        return answer == QMessageBox.StandardButton.Discard

    def _ask_save(self, name: str) -> QMessageBox.StandardButton:
        box = QMessageBox(QMessageBox.Icon.Warning, "imgfx", f"Save the changes to {name}?",
                          QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard
                          | QMessageBox.StandardButton.Cancel, self)
        box.setInformativeText("Your changes will be lost if you don't save them.")
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        return QMessageBox.StandardButton(box.exec())

    def _set_pipeline(self, pipeline: Pipeline, path: Path | None, notes_level: int = logging.INFO) -> None:
        """Replace the pipeline (new, opened or from a template) and show it."""
        self.set_picking(False, request=False)
        self.set_point_picking(None)
        self.pipeline = pipeline
        for note in pipeline.update_algorithms(self.algorithms):
            log.log(notes_level, note)
        self._doc_path = path
        self._modified = False
        self._history.clear()
        self._run_ids.clear()
        self._notes.clear()
        self._thumbs = {}
        layout.fill_missing(pipeline)  # pipelines and templates saved without positions
        empty = pipeline.empty_slots()
        self._update_title()
        self.node_view.clear()
        self._changed(structure=True, select=empty[0] if empty else pipeline.output_id(), edit=False)
        self.node_view.fit()

    # --- remembered folders: each file dialog has its own ---

    # dirs/<kind> per dialog: "open" (Open…), "import" (Import Network…), "save"
    # (Save As…), "add_image" (Add File…), "replace_image" (Replace File…). Render…
    # keeps its own in render/dir (used for untitled networks only). Only a choice made in that dialog moves its folder:
    # opening a template, a recent file or a dropped file moves none of them, so Save
    # As never starts in a templates folder because a template was opened.
    _LEGACY_DIRS = {"open": "pipelines", "import": "pipelines", "save": "pipelines",
                    "add_image": "images", "replace_image": "images"}

    @classmethod
    def _folder(cls, kind: str) -> str:
        """The folder the dialog `kind` was last used in; before that, the folder the
        shared setting of older versions kept (unless it is a templates folder), else
        the Documents folder for networks and none for images."""
        settings = QSettings()
        for key in (kind, cls._LEGACY_DIRS.get(kind)):
            saved = (settings.value(f"dirs/{key}") or "") if key else ""
            if saved and Path(saved).is_dir() and not _is_templates_folder(Path(saved)):
                return saved
        if kind in ("open", "import", "save"):
            return QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        return ""

    @staticmethod
    def _remember_folder(kind: str, path: str | Path) -> None:
        QSettings().setValue(f"dirs/{kind}", str(Path(path).absolute().parent))

    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open network", self._folder("open"), PIPELINE_FILTER)
        if path:
            self._remember_folder("open", path)
            self.open_document(path)

    def open_document(self, path: str | Path) -> None:
        """Open a .imgfx file: a pipeline (or sidecar) becomes the document, a template is applied."""
        if not self._maybe_save():
            return
        path = Path(path).absolute()
        try:
            doc = document.load(path, self.algorithms)
        except (OSError, PipelineError) as e:
            QMessageBox.warning(self, "Open", f"Could not open {path.name}:\n{e}")
            self._forget_recent(path)
            return
        for note in doc.notes:
            log.info(note)
        if doc.kind == "template":
            self._apply_template(doc)
            return
        self._add_recent(path)
        log.info("Opened %s (%d stage(s))", path, len(doc.pipeline.stages))
        self._set_pipeline(doc.pipeline, path if doc.kind == "pipeline" else None, logging.WARNING)
        if doc.kind == "render":  # an untitled copy of the rendered pipeline: Save asks where
            self._modified = True
            self._history.forget_saved()
            self._update_title()
        if doc.missing_files:
            shown = "\n".join(str(p) for p in doc.missing_files[:10])
            more = f"\n… and {len(doc.missing_files) - 10} more" if len(doc.missing_files) > 10 else ""
            QMessageBox.warning(self, "Open", f"{len(doc.missing_files)} file(s) not found:\n{shown}{more}\n\n"
                                "Select each one and use Replace File….")

    def import_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import network", self._folder("import"), PIPELINE_FILTER)
        if path:
            self._remember_folder("import", path)
            self.import_network(path)

    def import_network(self, path: str | Path) -> None:
        """Add the stages of a saved network (or template, or render sidecar) below the
        current one, unconnected to it, and select them so they can be moved together."""
        path = Path(path).absolute()
        try:
            doc = document.load(path, self.algorithms)
        except (OSError, PipelineError) as e:
            QMessageBox.warning(self, "Import Network", f"Could not import {path.name}:\n{e}")
            return
        added = self.pipeline.import_network(doc.pipeline, self.algorithms)
        for note in doc.notes + self.pipeline.update_algorithms(self.algorithms):
            log.warning(note)
        self.pipeline.positions.update(layout.place_below(self.pipeline, added))
        log.info("Imported %s (%d stage(s))", path.name, len(added))
        self._changed(structure=True)
        self.node_view.select_many(added)
        self.node_view.show_stages(added)
        if doc.missing_files:
            shown = "\n".join(str(p) for p in doc.missing_files[:10])
            QMessageBox.warning(self, "Import Network", f"{len(doc.missing_files)} file(s) not found:\n{shown}\n\n"
                                "Select each one and use Replace File….")

    def save(self) -> bool:
        if self._doc_path is None:
            return self.save_as()
        return self._write(self._doc_path)

    def save_as(self) -> bool:
        # An existing document starts beside itself, unless it lives in a templates folder.
        if self._doc_path is not None and not _is_templates_folder(self._doc_path.parent):
            start = str(self._doc_path)
        else:
            name = self._doc_path.name if self._doc_path else f"Untitled{document.EXTENSION}"
            start = str(Path(self._folder("save")) / name)
        path, _ = QFileDialog.getSaveFileName(self, "Save network", start, PIPELINE_FILTER)
        if not path:
            return False
        path = Path(path)
        self._remember_folder("save", path)
        if path.suffix.lower() != document.EXTENSION:
            path = path.with_name(path.name + document.EXTENSION)
        return self._write(path)

    def _write(self, path: Path) -> bool:
        try:
            document.save(path, Document(self.pipeline), self.algorithms)
        except (OSError, PipelineError) as e:
            QMessageBox.warning(self, "Save", f"Could not save {path.name}:\n{e}")
            return False
        log.info("Saved %s", path)
        self._doc_path = path.absolute()
        self._modified = False
        self._history.mark_saved()
        self._add_recent(self._doc_path)
        self._update_title()
        return True

    def _recent(self) -> list[str]:
        return [p for p in (QSettings().value("recent/files") or []) if p]

    def _add_recent(self, path: Path) -> None:
        paths = [str(path)] + [p for p in self._recent() if p != str(path)]
        QSettings().setValue("recent/files", paths[:MAX_RECENT])

    def _forget_recent(self, path: Path) -> None:
        QSettings().setValue("recent/files", [p for p in self._recent() if p != str(path)])

    def _fill_recent_menu(self) -> None:
        self._recent_menu.clear()
        for p in self._recent():
            act = self._recent_menu.addAction(Path(p).name, lambda p=p: self.open_document(p))
            act.setToolTip(p)
        if self._recent_menu.isEmpty():
            self._recent_menu.addAction("No Recent Files").setEnabled(False)
        else:
            self._recent_menu.addSeparator()
            self._recent_menu.addAction("Clear Menu", lambda: QSettings().setValue("recent/files", []))

    # --- templates ---

    def _fill_template_menu(self, menu, action) -> None:
        """One submenu per template category, built-in templates first and then the
        user's (after a separator); choosing one calls `action(path)`."""
        menu.clear()
        templates = document.list_templates()
        for category, group in document.template_menu(templates):
            sub = menu.addMenu(category)
            sub.setToolTipsVisible(True)
            builtin = True
            for t in group:
                if builtin and not t.builtin and not sub.isEmpty():
                    sub.addSeparator()
                builtin = t.builtin
                act = sub.addAction(t.name, lambda path=t.path: action(path))
                act.setToolTip(t.description)
        if not templates:
            menu.addAction("No Templates").setEnabled(False)
        menu.addSeparator()
        menu.addAction("Show My Templates Folder", self._show_templates_folder)

    def _show_templates_folder(self) -> None:
        folder = document.user_templates_dir()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _apply_template(self, doc: Document) -> None:
        """A new untitled pipeline from the template, with its file slots empty."""
        pipeline = document.apply_template(doc)
        log.info("New network from template %r", doc.name)
        self._set_pipeline(pipeline, None, logging.WARNING)
        if pipeline.empty_slots():
            names = ", ".join(pipeline.stage(sid).slot or "File" for sid in pipeline.empty_slots())
            self.statusBar().showMessage(f"Choose files for: {names} (Replace File… or drop images)", 10000)

    def append_template(self, path: str | Path) -> None:
        """Add a template's stages to the end of the pipeline, fed by the output stage."""
        try:
            doc = document.load(path, self.algorithms)
            if doc.kind != "template":
                raise PipelineError(f"{Path(path).name} is not a template")
            added = document.append_template(self.pipeline, doc, self.algorithms)
        except (OSError, PipelineError) as e:
            QMessageBox.warning(self, "Append Template", f"Could not append the template:\n{e}")
            return
        for note in doc.notes + self.pipeline.update_algorithms(self.algorithms):
            log.warning(note)
        self.pipeline.positions.update(layout.place_block(self.pipeline, added))
        log.info("Appended template %r (%d stage(s))", doc.name, len(added))
        empty = [sid for sid in self.pipeline.empty_slots() if sid in added]
        if empty:
            names = ", ".join(self.pipeline.stage(sid).slot or "File" for sid in empty)
            self.statusBar().showMessage(f"Choose files for: {names} (Replace File… or drop images)", 10000)
        self._changed(structure=True, select=empty[0] if empty else self.pipeline.output_id())

    def save_as_template(self) -> None:
        if not self.pipeline.stages:
            return
        categories = [c for c, _ in document.template_menu(document.list_templates()) if c != document.OTHER]
        dialog = TemplateDialog(self.pipeline, self._doc_path.name.removesuffix(document.EXTENSION)
                                if self._doc_path else "", self,
                                categories=list(dict.fromkeys([*document.CATEGORIES, *categories])))
        if not dialog.exec():
            return
        doc = document.make_template(self.pipeline, dialog.name(), dialog.description(), dialog.slots(),
                                     dialog.category())
        target = next((t.path for t in document.list_templates([(document.user_templates_dir(), False)])
                       if t.name == doc.name), None)
        if target is not None and QMessageBox.question(
            self, "Save as Template", f"Replace your template {doc.name!r}?"
        ) != QMessageBox.StandardButton.Yes:
            return
        try:
            path = document.save_template(doc, algorithms=self.algorithms)
        except (OSError, PipelineError) as e:
            QMessageBox.warning(self, "Save as Template", f"Could not save the template:\n{e}")
            return
        log.info("Saved template %r to %s", doc.name, path)
        self.statusBar().showMessage(f"Saved template {doc.name!r}", 5000)

    # --- drag and drop of images and pipeline files ---

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and all(u.isLocalFile() for u in event.mimeData().urls()):
            event.acceptProposedAction()

    def dropEvent(self, event):
        merge = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if merge and Path(path).suffix.lower() in (document.EXTENSION, ".json"):
                self.import_network(path)  # ⌥-drop: import, not open
            else:
                self.add_file(path)

    # --- editing the pipeline ---

    def _selected(self) -> int | None:
        return self.node_view.current_id()

    def add_file_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Add image file", self._folder("add_image"), IMAGE_FILTER)
        if paths:
            self._remember_folder("add_image", paths[0])
        for path in paths:
            self.add_file(path)

    def add_file(self, path: str, pos: tuple[float, float] | None = None) -> None:
        """Add an image as a file stage (filling the first empty template slot, if any),
        at `pos` in the network if given; a .imgfx file is opened instead."""
        if Path(path).suffix.lower() in (document.EXTENSION, ".json"):
            self.open_document(path)
            return
        empty = self.pipeline.empty_slots()
        if empty:
            log.info("%s: %s", self.pipeline.stage(empty[0]).slot or "File", path)
            self.pipeline.set_path(empty[0], path)
            if len(empty) == 1:
                self.statusBar().clearMessage()  # "Choose files for: ..."
            self._changed(structure=True, select=empty[0])
            return
        after = self._selected()
        if not any(isinstance(s, FileStage) for s in self.pipeline.stages):
            after = None
        sid = self.pipeline.add_file(path, after=after)
        if not any(isinstance(s, FileStage) for s in self.pipeline.stages if s.id != sid) and self.pipeline.index(sid):
            self.pipeline.move(sid, 0)  # the first file sets the canvas
        if pos is not None:
            self.pipeline.set_position(sid, pos)
        log.info("Added %s", path)
        self._changed(structure=True, select=sid)

    def open_image(self, path: str) -> None:
        """Command line: open a .imgfx file, or replace the canvas file (or add one if there is none)."""
        if Path(path).suffix.lower() in (document.EXTENSION, ".json"):
            self.open_document(path)
            return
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
        stage = self.pipeline.stage(sid)
        title = f"Choose a file for {stage.slot}" if stage.path is None and stage.slot else "Replace image file"
        path, _ = QFileDialog.getOpenFileName(self, title, self._folder("replace_image"), IMAGE_FILTER)
        if path:
            self._remember_folder("replace_image", path)
            self.pipeline.set_path(sid, path)
            if not self.pipeline.empty_slots():
                self.statusBar().clearMessage()
            self._changed(structure=True)

    def add_algorithm(self, alg_id: str, source: int | None = None, pos: tuple[float, float] | None = None) -> None:
        """Add an algorithm stage, wired automatically from the selected stage, or with
        its first input that takes it fed by `source`; at `pos` in the network if given
        (otherwise next to its inputs)."""
        alg = self.algorithms[alg_id]
        after = source if source is not None else self._selected()
        sid = self.pipeline.add_algorithm(alg, self.algorithms, after=after)
        if source is not None and source not in self.pipeline.stage(sid).inputs:
            k = next((k for k, t in enumerate(alg.types)
                      if self.pipeline.connection(t, source, self.algorithms) is not None), None)
            if k is not None:
                self.pipeline.set_input(sid, k, source)
        self.pipeline.set_values(sid, alg.defaults(self._first_input_referred(sid)))
        if pos is not None:
            self.pipeline.set_position(sid, pos)
        self._changed(structure=True, select=sid)

    def connect_inputs(self, changes: list) -> None:
        """Connections made in the network: [(stage id, input index, source id or None)]."""
        try:
            for sid, k, source in changes:
                self.pipeline.set_input(sid, k, source)
        except PipelineError as e:
            self.statusBar().showMessage(str(e), 5000)
        self._changed(structure=True, select=changes[-1][0] if changes else None)

    def set_canvas_file(self, sid: int) -> None:
        """Use a file stage as the canvas (its size and scale apply to the whole pipeline)."""
        self.pipeline.set_canvas_file(sid)
        log.info("Canvas: %s", self.pipeline.stage(sid).title)
        self._changed(structure=True, select=sid)

    def _first_input_referred(self, stage_id: int) -> str | None:
        """"display" or "scene" for the stage's first input, if it has been evaluated."""
        stage = self.pipeline.stage(stage_id)
        if isinstance(stage, FileStage) or not stage.inputs or stage.inputs[0] is None:
            return None
        cached = self.evaluator.cached(self.pipeline.snapshot(), stage.inputs[0])
        return cached.referred if cached else None

    def remove_stage(self) -> None:
        """Remove the selected stages. Their users are reconnected one removal at a time,
        so the users of a removed chain end up on the first stage before it."""
        ids = self.node_view.selected_ids()
        if not ids:
            return
        i = min(self.pipeline.index(sid) for sid in ids)
        try:
            for sid in ids:
                self.pipeline.remove(sid, self.algorithms)
        except PipelineError as e:
            self.statusBar().showMessage(str(e), 5000)
        rest = self.pipeline.stages
        self._changed(structure=True, select=rest[min(i, len(rest) - 1)].id if rest else None)

    def _on_moved(self, positions: dict) -> None:
        """Cards moved in the network: saved with the pipeline, nothing to re-evaluate."""
        for sid, pos in positions.items():
            self.pipeline.set_position(sid, pos)
        self._record()

    def arrange(self) -> None:
        """Lay out every stage automatically, or only the selected ones when there are several."""
        chosen = self.node_view.selected_ids()
        if len(chosen) > 1:
            self.pipeline.positions.update(layout.arrange_in_place(self.pipeline, chosen))
            self._changed(structure=True)
            return
        if self.pipeline.stages:
            self.pipeline.positions = layout.arrange(self.pipeline.stages)
            self._changed(structure=True)
            self.node_view.fit()

    def set_output(self) -> None:
        sid = self._selected()
        if sid is not None:
            self.pipeline.set_output(sid)
            self._changed(structure=True, select=sid)

    def toggle_enabled(self) -> None:
        sid = self._selected()
        if sid is not None:
            enabled = not self.pipeline.stage(sid).enabled
            for other in self.node_view.selected_ids():
                self.pipeline.set_enabled(other, enabled)
            self._changed(structure=True)

    def toggle_stage(self, sid: int) -> None:
        """Disable one stage or enable it again (its card's power button)."""
        self.pipeline.set_enabled(sid, not self.pipeline.stage(sid).enabled)
        self._changed(structure=True)

    def duplicate_stages(self) -> None:
        """Copy the selected stages below themselves and select the copies (the one shown
        becomes its copy), so they can be moved together or tuned apart."""
        ids = self.node_view.selected_ids()
        if not ids:
            return
        shown = self._selected()
        copies = self.pipeline.duplicate(ids)
        self.pipeline.positions.update(layout.place_copies(self.pipeline, copies))
        log.info("Duplicated %d stage(s)", len(copies))
        self._changed(structure=True)
        self.node_view.select_many(list(copies.values()), primary=copies.get(shown))
        self.node_view.show_stages(list(copies.values()))

    def _update_enable_action(self) -> None:
        sid = self._selected()
        stage = self.pipeline.stage(sid) if sid is not None else None
        self._enable_act.setEnabled(stage is not None)
        self._enable_act.setText("&Enable Stage" if stage is not None and not stage.enabled else "&Disable Stage")

    def new_pipeline(self) -> None:
        if self._maybe_save():
            self._set_pipeline(Pipeline(), None)

    def _on_value_changed(self, name: str, value) -> None:
        sid = self._selected()
        if sid is not None:
            self.pipeline.set_value(sid, name, value)
            if self._point_pick == (sid, name):
                self.viewer.set_marker(self.pipeline.stage(sid).values.get(name))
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
            self._run_stage(sid)

    def _run_stage(self, sid: int) -> None:
        """Run a slow (LIVE = False) stage: its panel's Run, or Run It beside the note."""
        if not any(s.id == sid for s in self.pipeline.stages):
            return
        self._run_ids.add(sid)
        if sid == self._selected():
            self.stage_panel.set_running(True)
        self.node_view.clear_message()  # "click Run" no longer applies
        self._request(side_run=None if self._feeds_output(sid) else sid)

    def _on_request_toggled(self, on: bool) -> None:
        """Slow (LIVE = False) stages wait for Run, or (off) run like any other stage."""
        if not on:  # nothing waits for Run any more
            self._notes = {k: v for k, v in self._notes.items() if v != "needs Run"}
            self.node_view.set_thumbnails(self._thumbs, self._notes)
            self.node_view.clear_message()  # an error comes back with the new evaluation
        self._show_panel()
        self._request()

    def _allowed_runs(self) -> frozenset[int]:
        """The slow stages the preview may run: those asked for, or all of them unless
        Run Slow Stages Only on Request is on."""
        if self._on_request_act.isChecked():
            return frozenset(self._run_ids)
        return frozenset(s.id for s in self.pipeline.stages)

    def _on_selected(self, sid) -> None:
        if self._picking is not None and sid != self._picking:
            self.set_picking(False, request=False)
        if self._point_pick is not None and sid != self._point_pick[0]:
            self.set_point_picking(None)
        self._show_panel()
        self._request()

    # --- colour picking ---

    def _pick_input(self) -> int | None:
        """The stage the picker samples (the picking stage's first input), if it still can."""
        sid = self._picking
        if sid is None or sid not in {s.id for s in self.pipeline.stages}:
            return None
        stage = self.pipeline.stage(sid)
        alg = self.algorithms.get(getattr(stage, "algorithm", None))
        if alg is None or alg.pick is None or not stage.inputs or stage.inputs[0] is None:
            return None
        return stage.inputs[0]

    def set_picking(self, on: bool, request: bool = True) -> None:
        """Turn the colour picker on for the selected stage, or off."""
        sid = self._selected()
        if on and (sid is None or not self.stage_panel.can_pick()):
            on = False
        if (sid if on else None) == self._picking:
            on_now = self._picking is not None
            self.stage_panel.set_picking(on_now)
            with QSignalBlocker(self._pick_act):
                self._pick_act.setChecked(on_now)
            return
        if on and self._point_pick is not None:
            self._point_pick = None  # one picking mode at a time
            self.stage_panel.set_point_picking(None)
            self.viewer.set_marker(None)
        self._picking = sid if on else None
        self._pick_view = None
        self.viewer.set_pick_mode(on)
        self.stage_panel.set_picking(on)
        with QSignalBlocker(self._pick_act):
            self._pick_act.setChecked(on)
        if on:
            self.statusBar().showMessage("Click the image to pick a colour; Shift-click adds to the selection; Esc ends.", 8000)
        if request:
            self._request()

    def _stop_picking(self) -> None:
        """Esc: end colour picking and placing points."""
        self.set_point_picking(None)
        self.set_picking(False)

    # --- placing points (⌖ Pick) ---

    def _on_point_pick_toggled(self, name: str, on: bool) -> None:
        self.set_point_picking(name if on else None)

    def set_point_picking(self, name: str | None) -> None:
        """Place the selected stage's point parameter `name` by clicking or dragging on
        the viewer (which keeps showing the result), or stop (None)."""
        sid = self._selected()
        if name is not None and sid is None:
            name = None
        if name is not None:
            self.set_picking(False)  # one picking mode at a time
        self._point_pick = (sid, name) if name is not None else None
        self.stage_panel.set_point_picking(name)
        if self._picking is None:
            self.viewer.set_pick_mode(name is not None, drag=True)
        self.viewer.set_marker(self.pipeline.stage(sid).values.get(name) if name is not None else None)
        if name is not None:
            self.statusBar().showMessage("Click or drag on the result to place the point; Esc ends.", 8000)

    def _on_point_picked(self, fx: float, fy: float) -> None:
        sid, name = self._point_pick
        stage = self.pipeline.stage(sid) if sid in {s.id for s in self.pipeline.stages} else None
        alg = self.algorithms.get(getattr(stage, "algorithm", None))
        if alg is None or name not in alg.params:
            self.set_point_picking(None)
            return
        value = alg.params[name].coerce((fx, fy))
        self.viewer.set_marker(value)
        if value != stage.values.get(name):
            self.pipeline.set_value(sid, name, value)
            self.stage_panel.set_param_value(name, value)
            self._changed()

    def _on_picked(self, fx: float, fy: float, extend: bool) -> None:
        if self._point_pick is not None:
            self._on_point_picked(fx, fy)
            return
        source = self._pick_input()
        if source is None:
            self.set_picking(False)
            return
        sid = self._picking
        stage = self.pipeline.stage(sid)
        alg = self.algorithms[stage.algorithm]
        cached = self.evaluator.cached(self.pipeline.snapshot(), source)
        colour = sample_colour(cached.array, fx, fy) if cached is not None else None
        if colour is None:
            self.statusBar().showMessage("No colour to pick there.", 4000)
            return
        try:
            values = apply_pick(alg, colour, stage.values, extend)
        except AlgorithmError as e:
            log.error("%s", e)
            if e.details:
                log.debug("%s", e.details)
            return
        lab = color.rgb_to_oklab(np.maximum(np.array(colour, np.float32), 0))
        hue = float(np.degrees(np.arctan2(lab[2], lab[1]))) % 360
        sat = 100 * float(color.okhsv_saturation(lab))
        log.info("%s lightness %.2f · saturation %.0f %% · hue %.0f°",
                 "Added to the selection:" if extend else "Picked:", lab[0], sat, hue)
        for name, value in values.items():
            if value != stage.values.get(name):
                self.pipeline.set_value(sid, name, value)
        self._show_panel()
        self._changed()

    def _show_pick_input(self) -> None:
        """While picking: the viewer shows the picking stage's first input."""
        source = self._pick_input()
        entry = self.evaluator.cached_entry(self.pipeline.snapshot(), source) if source is not None else None
        if entry is None:
            return
        key, result = entry
        if self._pick_view is None or self._pick_view[0] != key:
            image, hist = display_image(result.array)
            self._pick_view = (key, image, hist)
        _, image, hist = self._pick_view
        self.histogram.setVisible(hist is not None)
        self.histogram.set_histogram(hist)
        self.viewer.set_image(image, keep_view=True)

    def _changed(self, structure: bool = False, select: int | None = None, edit: bool = True) -> None:
        """After any edit: mark it edited, redraw the network (if stages or wiring changed), re-render.
        `edit` False: the pipeline was replaced, reloaded or undone, not changed by the user."""
        if structure:
            layout.fill_missing(self.pipeline)  # new stages get a spot next to their inputs
        if edit:
            self._record()
        else:
            self._baseline = self.pipeline.state()  # replaced, reloaded or undone: not a step
            self._update_undo_actions()
        if structure:
            if select is None and self._selected() not in {s.id for s in self.pipeline.stages}:
                select = self.pipeline.output_id()
            self.node_view.refresh(self.pipeline, self.algorithms, self._thumbs, self._notes, select)
            self._update_types()
            self._show_panel()
        self._request()

    # --- undo and redo ---

    def _record(self) -> None:
        """After an edit: a step in the history, if the network changed."""
        state = self.pipeline.state()
        if state != self._baseline:
            self._history.record(self._baseline, state, describe(self._baseline, state, self.algorithms))
            self._baseline = state
        modified = not self._history.at_saved  # a slider dragged back to the saved value is unedited
        if modified != self._modified:
            self._modified = modified
            self._update_title()
        self._update_undo_actions()

    def undo(self) -> None:
        step = self._history.undo(self.pipeline.state())
        if step is not None:
            self._go_to(*step, "Undo")

    def redo(self) -> None:
        step = self._history.redo(self.pipeline.state())
        if step is not None:
            self._go_to(*step, "Redo")

    def _go_to(self, state, change: Change, verb: str) -> None:
        """Put back a state from the history and select the stages the step touched."""
        self.pipeline.restore(state)
        for note in self.pipeline.update_algorithms(self.algorithms):  # reloaded since?
            log.debug(note)
        ids = {s.id for s in self.pipeline.stages}
        if self._picking is not None and self._picking not in ids:
            self.set_picking(False, request=False)
        if self._point_pick is not None and self._point_pick[0] not in ids:
            self.set_point_picking(None)
        touched = [sid for sid in change.touched if sid in ids]
        self._changed(structure=True, select=touched[0] if touched else None, edit=False)
        if len(touched) > 1:
            self.node_view.select_many(touched, primary=touched[0])
        self._modified = not self._history.at_saved
        self._update_title()
        self._update_undo_actions()
        log.info("%s %s", verb, change.label)

    def _update_undo_actions(self) -> None:
        undo, redo = self._history.undo_label(), self._history.redo_label()
        self._undo_act.setEnabled(undo is not None)
        self._undo_act.setText(f"&Undo {undo}" if undo else "&Undo")
        self._redo_act.setEnabled(redo is not None)
        self._redo_act.setText(f"&Redo {redo}" if redo else "&Redo")

    def _show_panel(self) -> None:
        self._update_enable_action()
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
        self.stage_panel.show_stage(self.pipeline, sid, self.algorithms, info, defaults,
                                    slow_on_request=self._on_request_act.isChecked())
        self.stage_panel.set_also_selected(len(self.node_view.selected_ids()) - 1)
        if self._point_pick is not None and self._point_pick[0] == sid:
            self.stage_panel.set_point_picking(self._point_pick[1])  # the panel was rebuilt

    # --- rendering ---

    def _viewed(self) -> int | None:
        """The stage evaluated for the viewer: the output stage (★), since selecting a stage
        only edits it; while picking, the picking stage (the viewer shows its first input)."""
        if self._picking is not None:
            if self._pick_input() is not None:
                return self._picking
            self.set_picking(False, request=False)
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
            self.preview.request(self.pipeline.snapshot(), side_run, self._allowed_runs())
            return
        viewed = self._viewed()
        if viewed is None:
            self.viewer.clear()
            self.histogram.set_histogram(None)
            self.viewing_label.setText("")
            self.canvas_label.setText("Canvas: —")
            return
        n = self.pipeline.index(viewed) + 1
        if self._picking is not None:
            m = self.pipeline.index(self._pick_input()) + 1
            self.viewing_label.setText(f"· stage {m}, picking for stage {n}")
        else:
            self.viewing_label.setText(f"· stage {n}" + (" (output)" if viewed == self.pipeline.output_id() else ""))
        self.preview.request(self.pipeline.snapshot(), viewed, self._allowed_runs())

    def _on_rendered(self, rendered: Rendered, thumbs: dict) -> None:
        self._run_ids.clear()
        self.stage_panel.set_running(False)
        self._notes = {k: v for k, v in self._notes.items() if k not in thumbs}
        self._update_thumbs(thumbs)
        self.node_view.clear_message()
        if rendered.stage_id != self._viewed():
            return  # a side run (see _request): the viewer keeps showing the output
        if self._picking is not None:
            self._show_pick_input()
            return
        self.histogram.setVisible(rendered.histogram is not None)
        self.histogram.set_histogram(rendered.histogram)
        c = rendered.canvas
        size = (c.full_width, c.full_height)
        self.viewer.set_image(rendered.image, keep_view=size == self._canvas_size)
        self._canvas_size = size
        self.canvas_label.setText(f"Canvas: {c.full_width} × {c.full_height}{self._canvas_note(c)}")
        self._info_label.setText(f"proxy {c.width} × {c.height}  ·  scale {c.scale:.3f}")
        sid = self._selected()
        if sid is not None and isinstance(self.pipeline.stage(sid), FileStage):
            self._show_panel()  # file info is known now

    def _canvas_note(self, c) -> str:
        """Says so when the canvas file can't be read and another file (or the network's
        canvas size) stands in for it."""
        if c.unreadable is None or not any(s.id == c.unreadable for s in self.pipeline.stages):
            return ""
        n = self.pipeline.index(c.unreadable) + 1
        if c.source is not None and any(s.id == c.source for s in self.pipeline.stages):
            return f"  (from stage {self.pipeline.index(c.source) + 1}: stage {n}, the canvas file, can't be read)"
        return f"  (stage {n}, the canvas file, can't be read)"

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
            self.node_view.show_message(f"Stage {n} is slow and runs only on request.", stage=sid, run=True)
        else:
            if known:
                self._notes[sid] = "error"
            self.node_view.show_message(f"Stage {n}: {error}" if known else str(error),
                                        stage=sid if known else None, details=getattr(error, "details", ""))
        self._update_thumbs(thumbs)

    def _update_thumbs(self, thumbs: dict) -> None:
        self._thumbs = thumbs
        self.node_view.set_thumbnails(thumbs, self._notes)
        self._update_types()

    def _update_types(self) -> None:
        """Show each evaluated stage's actual output type (e.g. rgb or rgba for a file)."""
        snap = self.pipeline.snapshot()
        types = {}
        for s in snap.stages:
            cached = self.evaluator.cached(snap, s.id)
            if cached is not None:
                types[s.id] = fields.data_type(cached.array)
        self.node_view.set_types(types)

    def _on_zoom(self, zoom: float) -> None:
        self._zoom_label.setText(f"Zoom {zoom * 100:.0f}%")

    # --- full render ---

    def _default_render_path(self) -> Path:
        first = self.pipeline.snapshot().canvas_file()
        if self._doc_path is not None:
            stem = self._doc_path.stem
        elif first is not None and first.path is not None:
            stem = first.path.stem
        else:
            stem = "render"
        # A saved network renders beside its .imgfx file; an untitled one where the
        # last render went, else where Save As would start.
        if self._doc_path is not None:
            folder = str(self._doc_path.parent)
        else:
            folder = QSettings().value("render/dir") or ""
            if not folder or not Path(folder).is_dir() or _is_templates_folder(Path(folder)):
                folder = self._folder("save")
        return Path(folder or Path.home()) / f"{stem}.exr"

    def render_dialog(self) -> None:
        if self.renderer.running():
            QMessageBox.information(self, "Render", "A render is already running.")
            return
        problems = render.check_renderable(self.pipeline.snapshot(), self.algorithms)
        if problems:
            QMessageBox.warning(self, "Render", "Cannot render yet:\n" + "\n".join(problems))
            return
        dialog = RenderDialog(self._default_render_path(), self)
        if not dialog.exec():
            return
        self.start_render(dialog.output(), dialog.extra(), dialog.half())

    def start_render(self, output: Path, extra: Path | None = None, half: bool = True) -> None:
        """Render the output stage in a subprocess (the pipeline as it is now)."""
        job = render.RenderJob.make(self.pipeline, self.algorithms, output, extra, half)
        self.render_bar.set_running(True)
        self.renderer.start(job)

    def cancel_render(self) -> None:
        self.renderer.cancel()

    def _on_render_progress(self, done: int, total: int, label: str) -> None:
        self.render_bar.set_progress(done, total, label)

    def _on_render_finished(self, outcome: str, event: dict) -> None:
        self.render_bar.set_running(False)
        if outcome == "done":
            names = ", ".join(Path(p).name for p in event.get("outputs", []))
            log.info("Render finished in %.1f s: %s (sidecar %s)", event.get("seconds", 0), names,
                     Path(event.get("sidecar", "")).name)
            self.statusBar().showMessage(f"Rendered {names} in {event.get('seconds', 0):.1f} s", 10000)
        elif outcome == "cancelled":
            log.info("Render cancelled")
            self.statusBar().showMessage("Render cancelled", 5000)
        else:
            message = event.get("message", "The render failed")
            if event.get("details"):
                log.error("%s", event["details"].rstrip())
            log.error("Render failed: %s", message)
            QMessageBox.warning(self, "Render", f"The render failed:\n{message}")
