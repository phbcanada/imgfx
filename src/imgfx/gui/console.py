"""Console pane: shows Python log records (debug, progress, errors) in the window.

Code anywhere (including worker threads) just uses `logging`; a handler on
the root logger forwards records to this widget through a queued Qt signal.
"""

import html
import logging

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

MAX_LINES = 5000

_LEVEL_COLORS = {
    logging.DEBUG: "#8a8a8a",
    logging.WARNING: "#d19a3a",
    logging.ERROR: "#e06c6c",
    logging.CRITICAL: "#e06c6c",
}

_LEVELS = [("Debug", logging.DEBUG), ("Info", logging.INFO), ("Warning", logging.WARNING)]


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
        self.emitter.record.emit(msg, record.levelno)


class Console(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._min_level = logging.DEBUG

        self._text = QPlainTextEdit()
        self._text.setReadOnly(True)
        self._text.setMaximumBlockCount(MAX_LINES)
        self._text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self._text.setStyleSheet("QPlainTextEdit { background: #1e1e1e; color: #d4d4d4; }")

        self._level_box = QComboBox()
        for name, level in _LEVELS:
            self._level_box.addItem(name, level)
        self._level_box.currentIndexChanged.connect(
            lambda i: setattr(self, "_min_level", self._level_box.itemData(i))
        )
        clear_btn = QPushButton("Clear")
        clear_btn.clicked.connect(self._text.clear)

        header = QHBoxLayout()
        title = QLabel("Console")
        title.setStyleSheet("font-weight: bold;")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(QLabel("Show:"))
        header.addWidget(self._level_box)
        header.addWidget(clear_btn)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 2, 6, 6)
        layout.addLayout(header)
        layout.addWidget(self._text, 1)

        self._handler = QtLogHandler()
        self._handler.emitter.record.connect(self.append)

    def attach(self, logger: logging.Logger | None = None) -> None:
        (logger or logging.getLogger()).addHandler(self._handler)

    def detach(self, logger: logging.Logger | None = None) -> None:
        (logger or logging.getLogger()).removeHandler(self._handler)

    def append(self, message: str, level: int = logging.INFO) -> None:
        """Filtering applies to new messages; lines already shown stay."""
        if level < self._min_level:
            return
        bar = self._text.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 2
        text = html.escape(message).replace("\n", "<br>")
        color = _LEVEL_COLORS.get(level)
        self._text.appendHtml(f'<span style="color:{color}">{text}</span>' if color else text)
        if at_bottom:
            bar.setValue(bar.maximum())
