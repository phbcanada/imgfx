"""Console pane: shows Python log records (debug, progress, errors) in the window.

Code anywhere (including worker threads) just uses `logging`; a handler on
the root logger forwards records to this widget through a queued Qt signal.
"""

import html
import logging

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QPlainTextEdit, QVBoxLayout, QWidget

MAX_LINES = 5000

_LEVEL_COLORS = {
    logging.DEBUG: "#8a8a8a",
    logging.WARNING: "#d19a3a",
    logging.ERROR: "#e06c6c",
    logging.CRITICAL: "#e06c6c",
}

LEVELS = [("Debug", logging.DEBUG), ("Info", logging.INFO), ("Warning", logging.WARNING)]


class _Emitter(QObject):
    record = Signal(str, int)  # formatted message, level


class QtLogHandler(logging.Handler):
    """Thread-safe: emits a signal, which Qt queues to the GUI thread."""

    def __init__(self):
        super().__init__()
        self.emitter = _Emitter()
        self.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d  %(message)s", datefmt="%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
        except Exception:
            self.handleError(record)
            return
        try:
            self.emitter.record.emit(msg, record.levelno)
        except RuntimeError:  # the console was destroyed (window closed) while a worker was logging
            pass


class Console(QWidget):
    """Log pane. Its controls (level, clear, show/hide) live in the View menu."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._min_level = logging.DEBUG

        self._text = QPlainTextEdit()
        self._text.setReadOnly(True)
        self._text.setMaximumBlockCount(MAX_LINES)
        self._text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self._text.setStyleSheet("QPlainTextEdit { background: #1e1e1e; color: #d4d4d4; }")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._text)

        self._handler = QtLogHandler()
        self._handler.emitter.record.connect(self.append)

    def min_level(self) -> int:
        return self._min_level

    def set_min_level(self, level: int) -> None:
        """Filtering applies to new messages; lines already shown stay."""
        self._min_level = level

    def clear(self) -> None:
        self._text.clear()

    def attach(self, logger: logging.Logger | None = None) -> None:
        (logger or logging.getLogger()).addHandler(self._handler)

    def detach(self, logger: logging.Logger | None = None) -> None:
        (logger or logging.getLogger()).removeHandler(self._handler)

    def append(self, message: str, level: int = logging.INFO) -> None:
        if level < self._min_level:
            return
        bar = self._text.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 2
        text = html.escape(message).replace("\n", "<br>")
        color = _LEVEL_COLORS.get(level)
        self._text.appendHtml(f'<span style="color:{color}">{text}</span>' if color else text)
        if at_bottom:
            bar.setValue(bar.maximum())
