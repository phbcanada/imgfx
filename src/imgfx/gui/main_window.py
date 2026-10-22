"""Main window: sources (left), operator settings (center), result viewer (right)."""

import logging
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QSettings, Qt, QThreadPool, Signal
from PySide6.QtGui import QAction, QActionGroup, QImage, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from imgfx.algorithms import Algorithm, discover
from imgfx.gui.console import LEVELS as CONSOLE_LEVELS, Console
from imgfx.gui.display import to_qimage
from imgfx.gui.histogram import HistogramWidget
from imgfx.gui.operator_panel import OperatorPanel
from imgfx.gui.preview import PreviewController, emit_if_alive
from imgfx.gui.source_slot import SourceSlot
from imgfx.gui.viewer import Viewer
from imgfx.io import RAW_EXTENSIONS, ImageLoadError
from imgfx.pipeline import SourceInfo
from imgfx.proxy import DEFAULT_MAX_LONG_SIDE, Proxy, get_proxy

log = logging.getLogger(__name__)

_RAW_PATTERNS = " ".join(f"*{ext} *{ext.upper()}" for ext in sorted(RAW_EXTENSIONS))
IMAGE_FILTER = (
    f"Images (*.png *.jpg *.jpeg *.tif *.tiff *.exr *.hdr *.bmp *.webp {_RAW_PATTERNS});;"
    f"Camera raw ({_RAW_PATTERNS});;"
    "All files (*)"
)


class _LoadSignals(QObject):
    finished = Signal(int, object, QImage)   # request id, Proxy, display image
    failed = Signal(int, str, str)           # request id, path, message


class _LoadTask(QRunnable):
    def __init__(self, request_id: int, path: Path, max_long_side: int, signals: _LoadSignals):
        super().__init__()
        self.request_id = request_id
        self.path = path
        self.max_long_side = max_long_side
        self.signals = signals

    def run(self):
        try:
            proxy = get_proxy(self.path, self.max_long_side)
            image = to_qimage(proxy.image)
        except ImageLoadError as e:
            log.error("%s", e)
            emit_if_alive(self.signals.failed, self.request_id, str(self.path), str(e))
        except Exception as e:
            log.exception("Unexpected error loading %s", self.path)
            emit_if_alive(self.signals.failed, self.request_id, str(self.path), f"{type(e).__name__}: {e}")
        else:
            emit_if_alive(self.signals.finished, self.request_id, proxy, image)


def _heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet("font-weight: bold; font-size: 14px;")
    return label


class MainWindow(QMainWindow):
    def __init__(self, max_long_side: int = DEFAULT_MAX_LONG_SIDE):
        super().__init__()
        self.setWindowTitle("imgfx")
        self._max_long_side = max_long_side
        self._request_id = 0
        self._last_dir = ""
        self.proxy_a: Proxy | None = None

        self._signals = _LoadSignals()
        self._signals.finished.connect(self._on_loaded)
        self._signals.failed.connect(self._on_failed)

        # Left: sources
        self.source_a = SourceSlot("Source A")
        self.source_a.open_requested.connect(self.open_dialog)
        self.source_a.file_dropped.connect(self.load_source)
        self.source_b = SourceSlot("Source B")
        self.source_b.set_unavailable("Needs a binary operator")
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(_heading("Sources"))
        left_layout.addWidget(self.source_a, 1)
        left_layout.addWidget(self.source_b, 1)

        # Center: operator and parameters
        self.operator_panel = OperatorPanel()
        self.operator_panel.changed.connect(self._request_render)
        center = QWidget()
        center_layout = QVBoxLayout(center)
        self.histogram = HistogramWidget()
        center_layout.addWidget(self.histogram)
        center_layout.addSpacing(6)
        center_layout.addWidget(_heading("Operator"))
        center_layout.addWidget(self.operator_panel, 1)

        self.preview = PreviewController(self)
        self.preview.result_ready.connect(self._on_rendered)
        self.preview.failed.connect(self.operator_panel.show_error)

        # Right: result
        self.viewer = Viewer()
        self.viewer.zoom_changed.connect(self._on_zoom)
        self.canvas_label = QLabel("Canvas: —")
        header = QHBoxLayout()
        header.addWidget(_heading("Result"))
        header.addStretch(1)
        header.addWidget(self.canvas_label)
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
        open_act = QAction("&Open…", self, shortcut=QKeySequence.StandardKey.Open, triggered=self.open_dialog)
        quit_act = QAction("&Quit", self, shortcut=QKeySequence.StandardKey.Quit, triggered=self.close)
        reload_act = QAction(
            "&Reload Algorithms", self, shortcut=QKeySequence("Ctrl+R"), triggered=self.reload_algorithms
        )
        file_menu.addAction(open_act)
        file_menu.addAction(reload_act)
        file_menu.addSeparator()
        file_menu.addAction(quit_act)

        view_menu = self.menuBar().addMenu("&View")
        fit_act = QAction("&Fit to Window", self, shortcut=QKeySequence("F"), triggered=self.viewer.fit)
        actual_act = QAction("&Actual Pixels", self, shortcut=QKeySequence("1"), triggered=self.viewer.actual_pixels)
        view_menu.addAction(fit_act)
        view_menu.addAction(actual_act)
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

    def closeEvent(self, event):
        self._save_settings()
        self.console.detach()
        super().closeEvent(event)

    # --- loading ---

    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open image", self._last_dir, IMAGE_FILTER)
        if path:
            self.load_source(path)

    def load_source(self, path: str) -> None:
        p = Path(path)
        self._last_dir = str(p.parent)
        self._request_id += 1
        self.source_a.set_loading(p.name)
        self.statusBar().showMessage(f"Loading {p}…")
        log.info("Opening %s", p)
        QThreadPool.globalInstance().start(_LoadTask(self._request_id, p, self._max_long_side, self._signals))

    def _on_loaded(self, request_id: int, proxy: Proxy, image: QImage) -> None:
        if request_id != self._request_id:
            log.debug("Dropped outdated load of %s", proxy.source.name)
            return
        self.statusBar().clearMessage()
        self.proxy_a = proxy
        name = proxy.source.name
        full = f"{proxy.full_width} × {proxy.full_height}"
        self.source_a.set_image(image, f"{name}\n{full}")
        # Show the source at once (fitted); the operator's result replaces it shortly.
        self.viewer.set_image(image)
        self.canvas_label.setText(f"Canvas: {full}")
        ph, pw = proxy.image.shape[:2]
        self._info_label.setText(f"{proxy.source}  ·  proxy {pw} × {ph}  ·  scale {proxy.scale:.3f}")
        log.info("%s is %s-referred; parameters reset to their defaults for it", name, proxy.referred)
        self.operator_panel.reset_for_input(proxy.referred)  # emits changed -> re-render

    # --- algorithms and preview ---

    def reload_algorithms(self) -> None:
        results = discover()
        ok = sum(isinstance(r, Algorithm) for r in results)
        failed = len(results) - ok
        log.info("Loaded %d algorithm(s)%s", ok, f", {failed} failed" if failed else "")
        self.operator_panel.set_algorithms(results)  # emits changed -> re-render

    def _request_render(self) -> None:
        if self.proxy_a is None:
            return
        alg, values = self.operator_panel.current()
        sources = [SourceInfo(referred=self.proxy_a.referred)]
        self.preview.request(alg, [self.proxy_a.image], values, self.proxy_a.scale, sources)

    def _on_rendered(self, result, image: QImage, hist) -> None:
        self.operator_panel.clear_error()
        self.histogram.set_histogram(hist)
        self.viewer.set_image(image, keep_view=True)

    def _on_failed(self, request_id: int, path: str, message: str) -> None:
        if request_id != self._request_id:
            return
        self.statusBar().showMessage(f"Failed to load {path}")
        self.source_a.set_error(message)

    def _on_zoom(self, zoom: float) -> None:
        self._zoom_label.setText(f"Zoom {zoom * 100:.0f}%")
