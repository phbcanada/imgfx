"""Full render from the GUI: the options dialog, the subprocess runner and the
Render… button with its progress bar (see imgfx.render for the subprocess)."""

from __future__ import annotations

import json
import logging
import shutil
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QSettings, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit,
    QMessageBox, QProgressBar, QPushButton, QStackedWidget, QToolButton, QWidget,
)

from imgfx import render

log = logging.getLogger(__name__)

RENDER_FILTER = "OpenEXR (*.exr);;16-bit TIFF (*.tif *.tiff)"
KILL_AFTER_MS = 3000  # after Cancel, how long the render may take to stop before it is killed


class RenderDialog(QDialog):
    """Where to write the render, the EXR precision and an optional 8-bit copy."""

    def __init__(self, default_path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Render")
        s = QSettings()
        self._path = QLineEdit(str(default_path))
        self._path.setMinimumWidth(420)
        self._path.textChanged.connect(self._update)
        browse = QPushButton("Choose…")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self._path, 1)
        row.addWidget(browse)
        self._precision = QComboBox()
        self._precision.addItems(["Half float", "Float (32-bit)"])
        self._precision.setCurrentIndex(0 if s.value("render/half", True, type=bool) else 1)
        self._extra = QCheckBox("Also write an 8-bit copy")
        self._extra.setChecked(s.value("render/extra", False, type=bool))
        self._extra_format = QComboBox()
        self._extra_format.addItems(["PNG", "JPEG"])
        self._extra_format.setCurrentText(s.value("render/extra_format", "PNG"))
        self._extra.toggled.connect(self._update)
        extra_row = QHBoxLayout()
        extra_row.addWidget(self._extra)
        extra_row.addWidget(self._extra_format)
        extra_row.addStretch(1)

        form = QFormLayout(self)
        form.addRow("File:", row)
        form.addRow("EXR precision:", self._precision)
        form.addRow("", extra_row)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Render")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self._update()

    def _update(self) -> None:
        self._precision.setEnabled(self.output().suffix.lower() == ".exr")
        self._extra_format.setEnabled(self._extra.isChecked())

    def _browse(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Render to", self._path.text(), RENDER_FILTER)
        if path:
            self._path.setText(path)

    def output(self) -> Path:
        path = Path(self._path.text().strip()).expanduser()
        if path.suffix.lower() not in (".exr", ".tif", ".tiff"):
            path = path.with_name(path.name + ".exr")
        return path

    def extra(self) -> Path | None:
        if not self._extra.isChecked():
            return None
        return self.output().with_suffix(".png" if self._extra_format.currentText() == "PNG" else ".jpg")

    def half(self) -> bool:
        return self._precision.currentIndex() == 0

    def accept(self) -> None:
        out = self.output()
        if not out.parent.is_dir():
            QMessageBox.warning(self, "Render", f"The folder {out.parent} does not exist.")
            return
        existing = [p for p in (out, self.extra(), render.sidecar_path(out)) if p is not None and p.exists()]
        if existing and QMessageBox.question(
            self, "Render", "Replace " + ", ".join(p.name for p in existing) + "?"
        ) != QMessageBox.StandardButton.Yes:
            return
        s = QSettings()
        s.setValue("render/half", self.half())
        s.setValue("render/extra", self._extra.isChecked())
        s.setValue("render/extra_format", self._extra_format.currentText())
        s.setValue("render/dir", str(out.parent))
        super().accept()


class RenderRunner(QObject):
    """Runs one render job in a subprocess (`python -m imgfx.render`) and reports on it."""

    progress = Signal(int, int, str)           # stages done, total, the stage running now
    finished = Signal(str, object)             # "done", "error" or "cancelled"; the final event (dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._process: QProcess | None = None
        self._job: render.RenderJob | None = None
        self._dir: Path | None = None
        self._buffer = b""
        self._last: dict = {}
        self._cancelling = False
        self._kill_timer = QTimer(self, singleShot=True, interval=KILL_AFTER_MS)
        self._kill_timer.timeout.connect(self._kill)

    def running(self) -> bool:
        return self._process is not None

    def start(self, job: render.RenderJob) -> None:
        if self.running():
            raise RuntimeError("a render is already running")
        self._job, self._buffer, self._last, self._cancelling = job, b"", {}, False
        self._dir = Path(tempfile.mkdtemp(prefix="imgfx-render-"))
        job_file = self._dir / "job.json"
        job_file.write_text(json.dumps(job.to_json()), encoding="utf-8")
        cmd = render.command(job_file)
        p = QProcess(self)
        p.readyReadStandardOutput.connect(self._read_events)
        p.readyReadStandardError.connect(self._read_stderr)
        p.finished.connect(self._on_finished)
        p.errorOccurred.connect(self._on_error)
        self._process = p
        log.info("Rendering to %s …", job.output)
        p.start(cmd[0], cmd[1:])

    def cancel(self) -> None:
        """Ask the render to stop (SIGTERM); kill it if it hasn't stopped in KILL_AFTER_MS."""
        if self._process is None or self._cancelling:
            return
        self._cancelling = True
        log.info("Cancelling the render …")
        self._process.terminate()
        self._kill_timer.start()

    def wait(self, ms: int = KILL_AFTER_MS) -> None:
        """Cancel and wait for the process to end (when the app quits)."""
        if self._process is None:
            return
        self.cancel()
        if not self._process.waitForFinished(ms):
            self._kill()
            self._process.waitForFinished(1000)

    def _kill(self) -> None:
        if self._process is not None:
            log.warning("The render did not stop; killing it")
            self._process.kill()

    def _read_events(self) -> None:
        self._buffer += bytes(self._process.readAllStandardOutput())
        *lines, self._buffer = self._buffer.split(b"\n")
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                log.info("render: %s", line.decode(errors="replace"))
                continue
            self._handle(event)

    def _handle(self, event: dict) -> None:
        kind = event.get("event")
        if kind == "progress":
            self.progress.emit(int(event["done"]), int(event["total"]), str(event["label"]))
        elif kind == "log":
            level = logging.getLevelName(event.get("level", "INFO"))
            logging.getLogger(event.get("name") or "imgfx.render").log(
                level if isinstance(level, int) else logging.INFO, "%s", event.get("message", ""))
        else:
            self._last = event

    def _read_stderr(self) -> None:
        text = bytes(self._process.readAllStandardError()).decode(errors="replace")
        for line in text.splitlines():
            if line.strip():
                log.info("render: %s", line)

    def _on_error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._last = {"event": "error", "stage": None, "message": f"Could not start {sys.executable}"}
            self._done()

    def _on_finished(self, code: int, status) -> None:
        self._read_events()
        self._read_stderr()
        if not self._last:
            if self._cancelling:
                self._last = {"event": "cancelled"}
            else:
                self._last = {"event": "error", "stage": None,
                              "message": f"The render process ended unexpectedly (exit code {code})"}
        self._done()

    def _done(self) -> None:
        self._kill_timer.stop()
        job, last = self._job, self._last
        if self._process is not None:
            self._process.deleteLater()
        self._process = self._job = None
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None
        # A killed render may leave the temporary file of an image it was writing.
        for path in (job.output, job.extra) if job else ():
            if path is not None:
                path.with_name(f".{path.stem}.partial{path.suffix}").unlink(missing_ok=True)
        kind = last.get("event", "error")
        self.finished.emit(kind if kind in ("done", "cancelled") else "error", last)


class RenderBar(QWidget):
    """The Render… button; while a render runs, its progress and a cancel button."""

    render_requested = Signal()
    cancel_requested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.button = QPushButton("Render…")
        self.button.setToolTip("Render the output stage (★) at full resolution (Ctrl+Shift+R)")
        self.button.clicked.connect(self.render_requested)
        self.bar = QProgressBar()
        self.bar.setTextVisible(True)
        cancel = QToolButton()
        cancel.setText("✕")
        cancel.setToolTip("Cancel the render")
        cancel.clicked.connect(self.cancel_requested)
        running = QWidget()
        row = QHBoxLayout(running)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.bar, 1)
        row.addWidget(cancel)
        self._stack = QStackedWidget()
        self._stack.addWidget(self.button)
        self._stack.addWidget(running)
        self._stack.setFixedHeight(max(self.button.sizeHint().height(), self.bar.sizeHint().height()) + 4)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._stack)

    def set_running(self, running: bool) -> None:
        self._stack.setCurrentIndex(1 if running else 0)
        if running:
            self.set_progress(0, 0, "Starting…")

    def set_progress(self, done: int, total: int, label: str) -> None:
        self.bar.setRange(0, max(total, 1) if total else 0)  # 0, 0: busy indicator
        self.bar.setValue(done)
        self.bar.setFormat(label if total == 0 or done >= total else f"{label} ({done + 1}/{total})")
