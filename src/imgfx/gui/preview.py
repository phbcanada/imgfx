"""Preview loop: debounced proxy renders on a worker thread.

A request starts a short timer; when it fires the latest request is rendered.
Only one render runs at a time. Requests that arrive meanwhile collapse into
one follow-up render, and results from outdated requests are dropped.
"""

import logging
import time
import traceback
from dataclasses import dataclass
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal
from PySide6.QtGui import QImage

from imgfx.algorithms import Algorithm
from imgfx.gui.display import to_qimage_and_histogram
from imgfx.pipeline import AlgorithmError, SourceInfo, evaluate

log = logging.getLogger(__name__)

DEBOUNCE_MS = 150


def emit_if_alive(signal, *args) -> None:
    """Emit from a worker thread; if the window was closed while the work ran, the
    signal's QObject is gone and there is nobody to tell, so drop it quietly."""
    try:
        signal.emit(*args)
    except RuntimeError:  # "Signal source has been deleted"
        pass


@dataclass(frozen=True)
class _Request:
    generation: int
    alg: Algorithm | None        # None: pass the first input through
    inputs: list[np.ndarray]
    values: dict[str, Any]
    scale: float
    sources: list[SourceInfo]


class _Signals(QObject):
    done = Signal(int, object, QImage, object, float)  # generation, result, display image, histogram, seconds
    failed = Signal(int, str, str)             # generation, message, details


class _RenderTask(QRunnable):
    def __init__(self, request: _Request, signals: _Signals):
        super().__init__()
        self.request = request
        self.signals = signals

    def run(self):
        r = self.request
        t0 = time.perf_counter()
        try:
            result = r.inputs[0] if r.alg is None else evaluate(r.alg, r.inputs, r.values, r.scale, r.sources)
            image, hist = to_qimage_and_histogram(result)
        except AlgorithmError as e:
            emit_if_alive(self.signals.failed, r.generation, str(e), e.details)
        except Exception as e:
            emit_if_alive(self.signals.failed, r.generation, f"{type(e).__name__}: {e}", traceback.format_exc())
        else:
            emit_if_alive(self.signals.done, r.generation, result, image, hist, time.perf_counter() - t0)


class PreviewController(QObject):
    result_ready = Signal(object, QImage, object)  # result array, display image, 3×256 histogram
    failed = Signal(str)                   # short message (details go to the log)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._generation = 0
        self._pending: _Request | None = None
        self._running = False
        self._signals = _Signals()
        self._signals.done.connect(self._on_done)
        self._signals.failed.connect(self._on_failed)
        self._timer = QTimer(self, singleShot=True, interval=DEBOUNCE_MS)
        self._timer.timeout.connect(self._start)

    def request(
        self,
        alg: Algorithm | None,
        inputs: list[np.ndarray],
        values: dict[str, Any],
        scale: float,
        sources: list[SourceInfo] | None = None,
    ) -> None:
        self._generation += 1
        self._pending = _Request(self._generation, alg, inputs, values, scale, list(sources or []))
        self._timer.start()

    def _start(self) -> None:
        if self._running or self._pending is None:
            return
        request, self._pending = self._pending, None
        self._running = True
        QThreadPool.globalInstance().start(_RenderTask(request, self._signals))

    def _finish(self) -> None:
        self._running = False
        if self._pending is not None and not self._timer.isActive():
            self._start()

    def _on_done(self, generation: int, result: np.ndarray, image: QImage, hist: np.ndarray, seconds: float) -> None:
        self._finish()
        if generation != self._generation:
            log.debug("Dropped outdated preview (%.0f ms)", seconds * 1000)
            return
        log.debug("Preview rendered in %.0f ms", seconds * 1000)
        self.result_ready.emit(result, image, hist)

    def _on_failed(self, generation: int, message: str, details: str) -> None:
        self._finish()
        if generation != self._generation:
            return
        log.error("%s", details.rstrip() or message)
        self.failed.emit(message)
